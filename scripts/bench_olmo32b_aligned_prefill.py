"""Measure aligned compact GEMMs using only a reusable per-device prefill workspace."""

import argparse
import fcntl
import os
from contextlib import ExitStack, contextmanager
from pathlib import Path
from unittest.mock import patch

import bench_olmo32b_combined_teacher as baseline
import olmo32b_group_value_metric as quality
import torch
import triton
from bench_olmo32b_combined_teacher_replay import placements_snapshot
from tokenizers import Tokenizer
from torch.nn import functional as F

from drydistill.compact_pair_prefill import CompactPairPrefill
from drydistill.compact_projection_prefill import CompactPrefillRows, _restore_rows
from drydistill.eval_data import sha256
from drydistill.eval_run import save
from drydistill.olmo_rope import olmo_layer_rope

resident, release = baseline.resident, baseline.release
REPORT = baseline.REPORT / "aligned_prefill_workspace"
TILE = 128
MAX_LOGIT_KL = 0.001
MAX_BOOT_USED_MIB = 2048
ARMS = ("teacher_a", "teacher_b", "student_combined", "student_aligned")


class AlignedPrefill:
    def __init__(self, native):
        self.projections = {}
        layout = {}
        for pair in native.pairs:
            for projection in (pair.query, pair.key):
                module = projection.module
                rows = module.weight.shape[0] - bool(module.diagonal)
                padded = (rows + TILE - 1) // TILE * TILE
                if rows == padded:
                    continue
                self.projections[projection] = rows, padded
                device = module.weight.device
                shape = module.weight.shape[1], module.weight.dtype
                if device in layout and layout[device][1:] != shape:
                    raise ValueError("Expected one native compact hidden width and dtype per GPU")
                layout[device] = max(layout.get(device, (0,))[0], padded), *shape
        self.workspace = {device: torch.empty((rows, hidden), device=device, dtype=dtype)
                          for device, (rows, hidden, dtype) in layout.items()}

    def aligned(self, projection, hidden, square=None):
        module = projection.module
        rows, padded = self.projections[projection]
        weight = self.workspace[hidden.device][:padded]
        weight[:rows].copy_(module.weight[:rows])
        weight[rows:].zero_()
        thin = F.linear(hidden, weight)
        if module.rank:
            energy = thin[..., projection.active:rows].float().square().sum(-1)
            if projection.diagonal is not None:
                energy = energy + (square if square is not None else hidden.float().square()) @ projection.diagonal
            energy = energy.sqrt().to(thin.dtype)
        else:
            energy = thin
        output = thin.new_empty((*thin.shape[:-1], module.out_features))
        token_rows = hidden.shape[0] * hidden.shape[1]
        with torch.cuda.device(hidden.device):
            _restore_rows[(triton.cdiv(token_rows * module.out_features, 512),)](
                thin, projection.inverse, energy, output, token_rows, thin.shape[-1], module.energy_slot,
                module.out_features, bool(module.rank), 512,
            )
        return output

    @contextmanager
    def active(self):
        with ExitStack() as stack:
            for projection in self.projections:
                def forward(hidden, square=None, *, proj=projection):
                    return self.aligned(proj, hidden, square)

                stack.enter_context(patch.object(projection, "forward", forward))
            yield


def parity(reference, candidate):
    timing_a, (logits_a, cache_a) = reference
    timing_b, (logits_b, cache_b) = candidate
    errors, kls, changes = [], [], []
    exact_ids = timing_a["delivered"] == timing_b["delivered"]
    for a, b in zip(logits_a, logits_b, strict=True):
        if a.shape != b.shape or not a.isfinite().all() or not b.isfinite().all():
            raise ValueError("Nonfinite or incompatible output support")
        high, low = a.float().log_softmax(-1), b.float().log_softmax(-1)
        kls.extend((high.exp() * (high - low)).sum(-1).cpu().flatten().tolist())
        errors.append(float((a.float() - b.float()).abs().max()))
        changes.append(int((a.view(torch.int16) != b.view(torch.int16)).sum()))
    for a, b in zip(cache_a.layers, cache_b.layers, strict=True):
        if a.keys.shape != b.keys.shape or a.values.shape != b.values.shape:
            raise ValueError("Alignment changed the cache shapes")
    return {"same_generated_ids": exact_ids, "max_logit_difference": max(errors), "max_kl": max(kls),
            "changed_logit_elements": sum(changes), "compared_elements": sum(t.numel() for t in logits_a),
            "both_cache_lengths": [cache_a.get_seq_length(), cache_b.get_seq_length()],
            "passes_output_screen": exact_ids and max(kls) <= MAX_LOGIT_KL}


def freeze(devices):
    previous = baseline.REPORT / "idle_replay"
    lock = previous / "protocol.json"
    language = quality.REPORT / "protocol.json"
    parent = resident.info(lock)
    boot = placements_snapshot(devices)
    if (parent["placement"] != list(map(str, devices)) or len(boot) != len(devices)
            or any(g["used_mib"] >= MAX_BOOT_USED_MIB or g["gpu_util_pct"] > 5 for g in boot)):
        raise ValueError("Use the same three idle GPUs as the reference timing run")
    plan = {**parent, "arms": list(ARMS), "orders": [[ARMS[i] for i in order] for order in resident.ORDERS],
            "source_lock": sha256(lock), "language_lock": sha256(language), "boot": boot,
            "relative_gate": "All 24 emitted IDs must match the combined student on each of the six requests. "
                             "On those matching prefixes require maximum full-softmax forward KL <=0.001. "
                             "Bitwise BF16 output equality is measured but not required for the aligned GEMM. "
                             "Open original 2K/8K language holdout only if both matching request classes exhibit "
                             "strict faster TTFT against the combined student and the pinned teacher A/A gate passes.",
            "changed_shape": "Copy each active Q/K weight to a reusable same-stream GPU workspace immediately before "
                             "the needed GEMM, and round the output-axis size up to 128. Pre-fill only. "
                             "Interleaved timing includes all copies and padding. Decoding stays on the same graphs.",
            "gemm_output_tile": TILE, "maximum_full_vocab_kl": MAX_LOGIT_KL,
            "maximum_boot_used_mib": MAX_BOOT_USED_MIB, "script_sha256": sha256(Path(__file__))}
    REPORT.mkdir(exist_ok=True)
    file = REPORT / "protocol.json"
    if file.exists():
        raise FileExistsError(file)
    save(file, plan)
    return plan, resident.info(language)


@torch.inference_mode()
def run(devices):
    plan, language = freeze(devices)
    torch.cuda.set_device(devices[0])
    torch.set_float32_matmul_precision("highest")
    torch.use_deterministic_algorithms(True)
    teacher = resident.allocate(release.SOURCE, devices)
    student = resident.allocate(release.DEFAULT_PACKAGE, devices, compact=True)
    results = {}
    statistic_plan = {**plan, "arms": list(baseline.ARMS)}
    with olmo_layer_rope(teacher), olmo_layer_rope(student):
        for name in baseline.CLASSES:
            request = plan["requests"][name]
            runtime = CompactPairPrefill(student, request["batch"])
            alignment = AlignedPrefill(runtime.rows)
            prompts = [torch.tensor(p["ids"], device=devices[0]) for p in request["prompts"]]
            checks = []
            with runtime.active():
                for prompt in prompts:
                    before = resident.stream(student, prompt, devices, audit=True)
                    with alignment.active():
                        after = resident.stream(student, prompt, devices, audit=True)
                    checks.append(parity(before, after))
                    del before, after
            save(REPORT / f"{name}_output_screen.json", checks)
            print(name, checks, flush=True)
            rows = []
            for repeat, order in enumerate(plan["orders"]):
                for j in range(len(prompts)):
                    index = (repeat + j) % len(prompts)
                    recorded = {}
                    for arm in order:
                        with ExitStack() as stack:
                            model = student if arm.startswith("student_") else teacher
                            if model is student:
                                stack.enter_context(runtime.active())
                                if arm == "student_aligned":
                                    stack.enter_context(alignment.active())
                            recorded[arm], _ = resident.stream(model, prompts[index], devices)
                    rows.append({"prompt": index, "round": repeat, "results": recorded})
            save(REPORT / f"{name}_rounds.json", rows)
            labels = dict(zip(ARMS, baseline.ARMS, strict=True))
            stats = baseline.score_rows([{**r, "results": {labels[k]: v for k, v in r["results"].items()}}
                                         for r in rows], statistic_plan)
            ttft = stats["ttft_ms"]
            opened = (all(c["passes_output_screen"] for c in checks) and ttft["teacher_comparison_qualified"]
                      and ttft["combined_vs_native"]["ci95_pct"][1] < 0)
            results[name] = {"stats": stats, "opens_broad_eval": opened, "padded_projections": len(alignment.projections),
                             "workspace_bytes": {str(device): w.numel() * w.element_size()
                                                 for device, w in alignment.workspace.items()}}
            save(REPORT / "result.json", {"cases": results, "role_aliases": labels})
            del alignment, runtime
            torch.cuda.empty_cache()
    held = None
    if all(r["opens_broad_eval"] for r in results.values()):
        del teacher
        native = CompactPrefillRows(student)
        aligned = AlignedPrefill(native)
        tokenizer = Tokenizer.from_file(str(release.DEFAULT_PACKAGE / "tokenizer.json"))
        with olmo_layer_rope(student), native.active(), aligned.active(), patch.object(quality, "REPORT", REPORT):
            held = quality.evaluate(student, tokenizer, language, "student_aligned", "holdout")
    save(REPORT / "result.json", {"protocol_sha256": sha256(REPORT / "protocol.json"), "cases": results,
                                  "role_aliases": labels, "frozen_language_holdouts": held})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--devices", nargs=3, type=int, default=(0, 2, 6))
    args = parser.parse_args()
    if len(set(args.devices)) != 3 or os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
        parser.error("Select three distinct GPUs and set CUBLAS_WORKSPACE_CONFIG=:4096:8")
    with ExitStack() as leases:
        for i in sorted(args.devices):
            lock = leases.enter_context((release.ROOT.parent / f"cuda{i}.lease").open("r+"))
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run([torch.device(f"cuda:{i}") for i in args.devices])
