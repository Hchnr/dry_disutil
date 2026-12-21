"""Measure a fixed-shape input lookup on the frozen long Qwen weight-parent request."""

import argparse
import hashlib
import os
import time
from itertools import permutations
from pathlib import Path
from statistics import median

import torch

from bench_olmo_bpe_native import gpu_snapshot
from bench_qwen15b_compiled_subspace import GENERATED, measure, parity, row_storage, wall_token_trace
import bench_qwen15b_weight_parent_runtime as previous
from bench_qwen15b_vocab_runtime import interval
from compression_nll import load_checkpoint
from prepare_qwen15b_weight_parent_runtime import RECEIPT, STATE, prepared_student
from score_qwen15b_vocab_subspace import read

from drydistill.eval_data import sha256
from drydistill.eval_run import save
from drydistill.qwen_parent_residual_input_kernel import FusedSingleTokenParentInput
from drydistill.qwen_parent_residual_kernel import FusedParentResidualOutput
from drydistill.qwen_vocab_subspace_runtime import SingleTokenSubspaceInput
from scripts.ifeval_run import verify


OUT = previous.BASE / "exact_parent_long_input"
LOCK = OUT / "protocol.json"
ROLES = ("teacher", "fused_output", "fused_input_output")
ORDERS = tuple(permutations(ROLES))
DEVICE = torch.device("cuda:7")
WORKSPACE = ":4096:8"


def input_probe_ids(logical_rows, threshold):
    ids = sorted(range(len(logical_rows)), key=lambda i: hashlib.sha256(f"qwen15b-fixed-input-proof-v1/{i}".encode()).digest())
    return {"exact": [i for i in ids if logical_rows[i] < threshold][:32],
            "low_rank": [i for i in ids if logical_rows[i] >= threshold][:32]}


def register():
    old = previous.checked()
    old_protocol = previous.REPORT / "deterministic_long_protocol.json"
    old_result = previous.REPORT / "deterministic_long_result.json"
    prior, result = read(old_protocol), read(old_result)
    if result["eager_fallback_protocol_sha256"] != sha256(old_protocol) or not result["cases"][0]["parity_passed"]:
        raise ValueError("Need the earlier deterministic exact long proof")
    prior_upper = result["cases"][0]["comparisons"]["fused_vs_teacher"]["wall_ms"]["ci95_pct"][1]
    if prior["cublas_workspace_config"] != WORKSPACE or prior_upper <= 5:
        raise ValueError("The registered long exact evidence no longer calls for this focused input test")
    m = read(Path(old["student"]["path"]) / "mapping.json")
    sources = [Path(__file__), previous.LOCK, old_protocol, old_result, RECEIPT,
               previous.BASE / "construction.json", previous.BASE / "general_quality/quality_gate_decisions.json",
               Path("src/drydistill/qwen_parent_residual_input_kernel.py"), Path("src/drydistill/qwen_parent_residual_kernel.py"),
               Path("scripts/prepare_qwen15b_weight_parent_runtime.py"), Path("scripts/bench_qwen15b_compiled_subspace.py"),
               Path("src/drydistill/qwen_vocab_subspace_runtime.py"), Path("src/drydistill/qwen_vocab_subspace.py")]
    current = {"sources_sha256": {str(p): sha256(p) for p in sources}, "staged_native_state_sha256": sha256(STATE),
               "student": old["student"], "teacher": old["teacher"], "archived_case": prior["case"], "device": str(DEVICE),
               "previous_upper_pct": prior_upper, "threshold_teacher_wall_upper_pct": 5,
               "probe_ids": input_probe_ids(m["tail_to_prototype"], m["physical_size"]), "bootstrap": old["bootstrap"],
               "orders": [list(order) for cycle in range(3) for order in (ORDERS if cycle % 2 == 0 else ORDERS[::-1])],
               "cublas_workspace_config": WORKSPACE, "deterministic_algorithms": True, "steps": GENERATED,
               "scope": "Original RU320 and 32 outputs. Teacher uses the same deterministic eager native path. Two student arms share "
                        "one verified staged checkpoint and the exact existing fused output head. The input change only applies to one "
                        "token and keeps native BF16 rank GEMM. No changes to TTFT delivery, shared cache, decoding length or argmax. "
                        "Require full forced/free BF16, IDs, and all occupied KV layers before timing. Same-request paired upper ≤+5%."}
    OUT.mkdir(parents=True, exist_ok=True)
    if LOCK.exists() and read(LOCK) != current:
        raise ValueError("The one registered long input variant changed")
    if not LOCK.exists():
        save(LOCK, current)
    return current


def bitwise(a, b):
    return a.dtype == b.dtype == torch.bfloat16 and a.view(torch.int16).equal(b.view(torch.int16))


def check_trace(trace, context):
    logits, ids, cache = trace
    if (logits.shape != (GENERATED, 1, 1, 151936) or logits.dtype != torch.bfloat16 or not logits.isfinite().all()
            or ids.numel() != GENERATED or cache.get_seq_length() != (context + GENERATED - 1) or len(cache.layers) != 28):
        raise ValueError("The verified native trace lost logical logits, ID delivery, or a valid cache layer")


def time_input(paths, ids):
    rows = []
    names = tuple(paths)
    for cycle in range(9):
        order = names if cycle % 2 == 0 else names[::-1]
        timings = {}
        for role in order:
            torch.cuda.synchronize(DEVICE)
            start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
            elapsed = time.perf_counter()
            start.record()
            for x in ids:
                paths[role](x)
            end.record()
            end.synchronize()
            timings[role] = {"cuda_us_per_token": start.elapsed_time(end) * 1000 / len(ids),
                             "wall_us_per_token": (time.perf_counter() - elapsed) * 1e6 / len(ids)}
        if cycle:
            rows.append(timings)
    return {"raw": rows, "medians": {role: {metric: median(r[role][metric] for r in rows) for metric in rows[0][role]}
                                    for role in names}}


@torch.inference_mode()
def run(plan):
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != WORKSPACE:
        raise ValueError("Use the registered deterministic cuBLAS workspace")
    torch.cuda.set_device(DEVICE)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    result = OUT / "result.json"
    if result.exists():
        raise FileExistsError(result)
    teacher_source = Path(plan["teacher"]["path"])
    for name, digest in plan["teacher"]["sha256"].items():
        verify(teacher_source / name, digest)
    teacher = load_checkpoint(teacher_source, DEVICE)
    student = prepared_student(plan["student"], str(DEVICE))
    old_input, old_head = student.get_input_embeddings(), student.get_output_embeddings()
    fused_head = FusedParentResidualOutput(old_head, True).eval()
    fused_input = FusedSingleTokenParentInput(old_input).eval()
    reference_input = SingleTokenSubspaceInput(old_input).eval()
    handles = {"native": old_input, "existing_fixed": reference_input, "new_fixed": fused_input}
    size = {role: row_storage(m) for role, m in (("teacher", teacher), ("student", student))}
    n = plan["archived_case"]["context"]
    ids = plan["archived_case"]["ids"]
    prefix = torch.tensor(ids[:n], device=DEVICE)[None]
    forced = torch.tensor(ids[n:], device=DEVICE).reshape(-1, 1, 1)
    physical = old_input.logical_rows.cpu().tolist()
    full = old_input.weight.size(0)
    input_proof = {}
    stored_probes = {}
    for category, tokens in {**plan["probe_ids"], "archived": sorted(set(ids))}.items():
        probes = [torch.tensor([[token]], device=DEVICE) for token in tokens]
        stored_probes[category] = probes
        matches = {name: 0 for name in ("existing_fixed", "new_fixed")}
        for x in probes:
            expected = old_input(x)
            for label, handle in (("existing_fixed", reference_input), ("new_fixed", fused_input)):
                matches[label] += bitwise(expected, handle(x))
        input_proof[category] = {"ids": tokens, "tokens": len(tokens), "rank_path_tokens": sum(physical[i] >= full for i in tokens),
                                 "bitwise_same_hidden_tokens": matches}
    if not all(x["bitwise_same_hidden_tokens"]["new_fixed"] == x["tokens"] for x in input_proof.values()):
        save(result, {"protocol_sha256": sha256(LOCK), "input_proof": input_proof, "parity_passed": False, "timed": False})
        return

    def configure(role, original=False):
        if role == "teacher":
            return teacher
        optimized = role == "fused_input_output"
        student.set_input_embeddings(old_input if original or not optimized else fused_input)
        student.set_output_embeddings(old_head if original else fused_head)
        return student

    if row_storage(configure("fused_input_output")) != size["student"]:
        raise ValueError("The same physical student picked up persistent weight or derived buffer bytes")

    pairs, continuation = {}, {}
    for mode, forced_input in (("forced", forced), ("free", None)):
        expected_teacher = wall_token_trace(teacher, prefix, forced_input)
        expected_student = wall_token_trace(configure("fused_output", original=True), prefix, forced_input)
        for role in ROLES:
            baseline = expected_teacher if role == "teacher" else expected_student
            match = wall_token_trace(configure(role), prefix, forced_input)
            check_trace(baseline, n)
            check_trace(match, n)
            pairs.setdefault(role, {})[mode] = parity(baseline, match)
            if mode == "free":
                continuation[role] = baseline[1].flatten().tolist()
        del expected_teacher, expected_student, match, baseline
    passed = all(previous.check_parity(p) for v in pairs.values() for p in v.values())
    evidence = {"protocol_sha256": sha256(LOCK), "physical_storage_bytes": size, "input_proof": input_proof, "parity": pairs,
                "parity_passed": passed, "original_free_ids": continuation,
                "student_free_new_rank_inputs": sum(physical[t] >= full for t in continuation["fused_input_output"][:-1]),
                "student_forced_new_rank_inputs": sum(physical[t] >= full for t in ids[n:])}
    save(OUT / "parity_receipt.json", evidence)
    if not passed:
        save(result, {**evidence, "timed": False})
        return

    observations = []
    before = gpu_snapshot(DEVICE)
    tokens = {k: torch.tensor(v[:-1], device=DEVICE).reshape(-1, 1, 1) for k, v in continuation.items()}
    for i, order in enumerate([*ORDERS[:2], *plan["orders"]]):
        entry = {}
        for role in order:
            timing = measure(configure(role), prefix, tokens[role], None, DEVICE)
            if timing["ids"] != continuation[role]:
                raise ValueError("Measured delivery differs from the verified original greedy output")
            entry[role] = timing
        if i >= 2:
            observations.append({"order": list(order), "values": entry})
            save(OUT / "timing_progress.json", {"protocol_sha256": sha256(LOCK), "rounds": observations})
            print("Long Qwen exact matched round", len(observations), {k: round(t["wall_ms"], 2) for k, t in entry.items()}, flush=True)
    fields = ("ttft_ms", "decode_ms_per_token", "wall_ms", "ttft_cuda_ms", "decode_cuda_ms_per_token", "cuda_ms", "request_peak_extra_bytes")
    contrasts = {}
    for numerator, denominator in (("fused_input_output", "teacher"), ("fused_output", "teacher"),
                                   ("fused_input_output", "fused_output")):
        comparisons = {}
        for field in fields:
            differences = [100 * (t["values"][numerator][field] / t["values"][denominator][field] - 1) for t in observations]
            comparisons[field] = {"median_pct": median(differences), "ci95_pct": interval(differences, plan["bootstrap"])}
        contrasts[f"{numerator}_vs_{denominator}"] = comparisons
    diagnostics = {name: time_input(handles, stored_probes[name]) for name in ("exact", "low_rank")}
    upper = contrasts["fused_input_output_vs_teacher"]["wall_ms"]["ci95_pct"][1]
    result_data = {**evidence, "timed": True, "rounds": observations, "contrasts": contrasts, "device_before": before,
                   "device_after": gpu_snapshot(DEVICE), "input_microbench": diagnostics, "teacher_wall_upper_pct": upper,
                   "gate_passed": upper <= plan["threshold_teacher_wall_upper_pct"]}
    save(result, result_data)
    print("Deterministic long Qwen request", result_data["gate_passed"], contrasts["fused_input_output_vs_teacher"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "run"))
    args = parser.parse_args()
    torch.set_num_threads(8)
    plan = register()
    if args.action == "run":
        run(plan)
