"""Build a sidecar-only release and audit native and optional exact Qwen routes."""

import argparse
import gc
import os
from itertools import permutations
from pathlib import Path
from statistics import median
from unittest.mock import patch

import torch

import bench_qwen15b_weight_parent_combined as timing
import score_qwen15b_ffn_input_complement as experiment
from bench_olmo_bpe_native import gpu_snapshot
from bench_qwen15b_compiled_subspace import parity, row_storage
from bench_qwen15b_vocab_runtime import interval
from bench_qwen15b_weight_parent_runtime import check_parity
from compression_nll import load_checkpoint
from prepare_qwen15b_weight_parent_runtime import RECEIPT
from score_qwen15b_rank512_fisher import check_files
from score_qwen15b_vocab_subspace import ASSETS, read
from verify_qwen15b_weight_parent_prefill_and_decode import trajectory

from drydistill.eval_data import sha256
from drydistill.eval_run import save
from drydistill.qwen_input_complement import (
    FORMAT, MANIFEST, BatchedInputComplement, checkpoint_manifest, load_qwen_input_complement,
)
from drydistill.qwen_parent_residual_kernel import FusedParentResidualOutput

REPORT = experiment.REPORT / "deployment"
SOURCE = timing.REPORT / "protocol.json"
DEVICE = torch.device("cuda:1")
RELEASE = Path("/tmp/dry_disutil_20261218/qwen15b_rank128_ffn_input_complement/release")
WORKSPACE = ":4096:8"
SELECT = ("b2_c4_ru_320_mixed", "b2_en_ru_320")
ROLES = ("teacher_a", "teacher_b", "native", "fast")
METRICS = ("ttft_ms", "wall_ms", "decode_ms_per_step", "ttft_cuda_ms", "cuda_ms")


def export():
    build = read(experiment.REPORT / "construction.json")
    receipt = read(experiment.REPORT / "qualification_receipt.json")
    initialization = read(RECEIPT)
    if (receipt["qualification"] != "pass" or build["parameters"] != receipt["parameters"]
            or build["added_persisted_tensor_bytes"] != 0):
        raise ValueError("The same physical input-only candidate must have full quality qualification")
    info = {"format": FORMAT, "parameters": build["parameters"], "tensor_and_mapping_sha256": build["files"],
            "dictionary_sha256": build["cpu_dictionary_sha256"], "bank_sha256": build["bank_sha256"],
            "scale_sha256": initialization["native_scale_f32_sha256"], "decode_cpu_threads": 8}
    source = Path(build["path"])
    RELEASE.mkdir(parents=True, exist_ok=True)
    for asset in set(ASSETS) | set(build["files"]):
        target = RELEASE / asset
        if not target.exists():
            os.link(source / asset, target)
        if not os.path.samefile(source / asset, target):
            raise ValueError("The released tensor files must be the exact original physical artifacts")
    manifest = RELEASE / MANIFEST
    REPORT.mkdir(exist_ok=True)
    for path in (manifest, REPORT / MANIFEST):
        if path.exists() and read(path) != info:
            raise ValueError("The runtime sidecar changed")
        if not path.exists():
            save(path, info)
    checkpoint_manifest(RELEASE)
    receipt = {"release_checkpoint": str(RELEASE), "parameters": info["parameters"], "sidecar_bytes": manifest.stat().st_size,
               "manifest_sha256": sha256(manifest),
               "persistent_tensor_bytes": sum((RELEASE / name).stat().st_size
                                              for name in ("model.safetensors", "vocabulary.safetensors")),
               "added_persisted_tensor_bytes": 0, "teacher_or_staged_state_required_for_release_load": False}
    save(REPORT / "release_receipt.json", receipt)
    print("No-new-tensor normal sidecar directory", receipt, flush=True)


def freeze():
    old = read(SOURCE)
    references = (Path(__file__), SOURCE, REPORT / MANIFEST, REPORT / "release_receipt.json",
                  experiment.REPORT / "qualification_receipt.json", experiment.REPORT / "construction.json",
                  Path("src/drydistill/qwen_input_complement.py"),
                  Path("src/drydistill/qwen_parent_prefill_input.py"),
                  Path("src/drydistill/qwen_parent_residual_input_kernel.py"),
                  Path("src/drydistill/qwen_parent_residual_input_batch2_kernel.py"),
                  Path("src/drydistill/qwen_parent_residual_kernel.py"))
    orders = list(permutations(ROLES))
    plan = {"device": str(DEVICE), "workspace": WORKSPACE, "release": str(RELEASE), "teacher": old["teacher"],
            "source_sha256": {str(p): sha256(p) for p in references}, "bootstrap": old["bootstrap"],
            "requests": [item for item in old["cases"] if item["name"] in SELECT],
            "timing_roles": list(ROLES), "orders": [list(x) for x in orders],
            "scope": "Actual full BF16 logits, generated IDs and all valid DynamicCache values on two complete original "
                     "B2 native requests in forced and free modes. Compare freshly loaded release against verified "
                     "qualified experimental entry, then use its actual corrected input with exact hinted prefill, "
                     "native-shape compact BF16 reconstruction and fused output. Reuse on the exact same weights. "
                     "Benchmark only when bitwise parity passes. Timed mixed request uses a true continuation containing "
                     "an approximate input; other request uses per-model greedy replay. Teacher A/A in all 24 balanced "
                     "four-role rounds qualifies wall and TTFT separately at the original ±5% interval.",
            "optimization": "Fused head, exact request-hinted prefill and fixed shape B2 decode including existing "
                            "one/two-row native GEMMs. Fall back to exact native corrected decode with the same hinted "
                            "prefill and fused head if the fixed-shape decode does not pass bitwise."}
    lock = REPORT / "protocol.json"
    if lock.exists() and read(lock) != plan:
        raise ValueError("The package release verification protocol changed")
    if not lock.exists():
        save(lock, plan)
    return plan


def configure():
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != WORKSPACE:
        raise ValueError("Keep the same deterministic BF16 workspace")
    torch.cuda.set_device(DEVICE)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")


def requests(case):
    n = case["context"]
    ids = torch.tensor(case["request_ids"], device=DEVICE)
    return ids[:, :n].contiguous(), ids[:, n:].T.contiguous().unsqueeze(-1)


def factory(student):
    source, original_head = student.get_input_embeddings(), student.get_output_embeddings()
    decoded = BatchedInputComplement(source).eval()
    fast_head = FusedParentResidualOutput(original_head, True).eval()
    logical = source.logical_rows.cpu().tolist()

    def apply(role):
        student.set_input_embeddings(decoded if role == "fixed_decode" else source)
        student.set_output_embeddings(original_head if role == "native" else fast_head)
        return student

    return source, logical, apply, decoded


@torch.inference_mode()
def real_inputs(emb, decoded, requests_plan, logical):
    all_tokens = [int(i) for case in requests_plan for row in case["request_ids"] for i in row]
    cut = len(emb.weight)
    near = list(dict.fromkeys(i for i in all_tokens if logical[i] >= cut))
    exact = list(dict.fromkeys(i for i in all_tokens if logical[i] < cut))
    if len(near) < 2 or len(exact) < 2:
        raise ValueError("The real embedding test requires both exact and approximate token pairs")
    cases = {"B1_exact": [exact[0]], "B1_low": [near[0]], "B2_exact": exact[:2], "B2_low": near[:2],
             "B2_exact_low": [exact[0], near[0]], "B2_low_exact": [near[0], exact[0]]}
    out = {}
    for key, ids in cases.items():
        tokens = torch.tensor(ids, device=DEVICE)[:, None]
        ref, fast = emb(tokens), decoded(tokens)
        out[key] = {"ids": ids, "elements": ref.numel(),
                    "bitwise": torch.equal(ref.view(torch.int16), fast.view(torch.int16)),
                    "max_abs": float((ref.float() - fast.float()).abs().max())}
    return out


@torch.inference_mode()
def run(plan):
    configure()
    student = load_qwen_input_complement(Path(plan["release"]), str(DEVICE))
    print("Loaded real sidecar without any staged or teacher tensor", flush=True)
    control = experiment.native(str(DEVICE))
    source, logical, apply, decoded = factory(student)
    dense_head, staged_head = student.get_output_embeddings(), control.get_output_embeddings()
    package_state = {key: torch.equal(getattr(dense_head, key), getattr(staged_head, key))
                     for key in ("weight", "basis", "coefficients", "indices", "directions", "correction", "logical_rows")}
    package_state["input_projection"] = torch.equal(source.right_projection, control.get_input_embeddings().right_projection)
    if not all(package_state.values()):
        raise ValueError("A manifest-derived exact runtime tensor disagrees with the quality-stage runtime")
    units = real_inputs(source, decoded, plan["requests"], logical)
    checks = {}
    for case in plan["requests"]:
        prefix, forced = requests(case)
        embed = source.prefill(prefix, case["ids"], logical)
        prefill = torch.equal(embed.view(torch.int16), source(prefix).view(torch.int16))
        checks[case["name"]] = {"prefill_embedding_bitwise": prefill, "modes": {}}
        for mode, replay in (("forced", forced), ("free", None)):
            gold = trajectory(control, prefix, replay)
            reference = trajectory(apply("native"), prefix, replay)
            entry = {"release_reload_vs_qualified_experiment": parity(gold, reference),
                     "fixed_decode": parity(reference, trajectory(apply("fixed_decode"), prefix, replay, embed)),
                     "native_decode": parity(reference, trajectory(apply("native_decode"), prefix, replay, embed))}
            checks[case["name"]]["modes"][mode] = entry
            print(case["name"], mode, {k: check_parity(v) for k, v in entry.items()}, flush=True)
    current = {mode: all(check_parity(row[mode]) for case in checks.values() for row in case["modes"].values())
               for mode in ("release_reload_vs_qualified_experiment", "fixed_decode", "native_decode")}
    selected = ("fixed_decode" if current["fixed_decode"] and all(x["bitwise"] for x in units.values())
                else "native_decode" if current["native_decode"] else None)
    pass_parity = current["release_reload_vs_qualified_experiment"] and selected is not None
    save(REPORT / "exactness.json", {"protocol_sha256": sha256(REPORT / "protocol.json"), "package_vs_quality_state": package_state,
          "real_input_unit_checks": units, "all_mode_gates": current, "checked": checks, "selected_timing_variant": selected,
          "passed": pass_parity, "student_device_storage": row_storage(apply("native"))})
    if not pass_parity:
        return
    del control, staged_head
    gc.collect()
    teacher_path = Path(plan["teacher"]["path"])
    check_files(teacher_path, plan["teacher"]["sha256"])
    teacher = load_checkpoint(teacher_path, str(DEVICE))
    records = []
    for case in plan["requests"]:
        prefix, original = requests(case)
        force = original if case["timing_mode"] == "forced" else None
        teacher_base = trajectory(teacher, prefix, force)
        student_base = trajectory(apply("native"), prefix, force)
        if not check_parity(parity(teacher_base, trajectory(teacher, prefix, force))):
            raise ValueError("Teacher A/A changed exact native outputs")
        replay = {role: force if force is not None else (teacher_base if role.startswith("teacher") else student_base)[1][:-1].contiguous()
                  for role in ROLES}
        expected = {role: (teacher_base if role.startswith("teacher") else student_base)[1].flatten().tolist()
                    for role in ROLES}
        del teacher_base, student_base
        rows, start = [], gpu_snapshot(DEVICE)
        with patch.multiple(timing, DEVICE=DEVICE, parent_prefill_embeddings=lambda vocab, ids, host, mapping:
                           vocab.prefill(ids, host, mapping)):
            for j, order in enumerate([plan["orders"][0], plan["orders"][-1], *plan["orders"]]):
                result = {}
                for role in order:
                    net = teacher if role.startswith("teacher") else apply(selected if role == "fast" else "native")
                    result[role] = timing.measure(net, prefix, replay[role], case["ids"],
                                                  source if role == "fast" else None, logical)
                    if result[role]["ids"] != expected[role]:
                        raise ValueError("The timed teacher or student changed its proven exact transaction")
                if j >= 2:
                    rows.append({"order": order, "roles": result})
                    save(REPORT / "timing_progress.json", {"name": case["name"], "rounds": rows})
        comparisons = {}
        for metric in METRICS:
            values = [{role: row["roles"][role][metric] for role in ROLES} for row in rows]
            samples = {"aa": [(x["teacher_a"] / x["teacher_b"] - 1) * 100 for x in values],
                       "fast_vs_teacher": [(x["fast"] / ((x["teacher_a"] + x["teacher_b"]) / 2) - 1) * 100 for x in values],
                       "fast_vs_native": [(x["fast"] / x["native"] - 1) * 100 for x in values]}
            stats = {role: {"median_pct": median(v), "ci95_pct": interval(v, plan["bootstrap"])} for role, v in samples.items()}
            aa = stats["aa"]["ci95_pct"]
            stats["fair_teacher"] = aa[0] >= -5 and aa[1] <= 5
            stats["fast_within_teacher_upper_5pct"] = stats["fair_teacher"] and stats["fast_vs_teacher"]["ci95_pct"][1] <= 5
            comparisons[metric] = stats
        records.append({"case": case["name"], "rounds": len(rows), "metrics": comparisons, "raw": rows,
                        "gpu_before": start, "gpu_after": gpu_snapshot(DEVICE)})
        print("Balanced B2 runtime", case["name"], comparisons["wall_ms"], comparisons["ttft_ms"], flush=True)
        save(REPORT / "timing.json", {"protocol_sha256": sha256(REPORT / "protocol.json"), "selected": selected,
                                     "completed": records, "student_device_storage": row_storage(apply("native")),
                                     "teacher_device_storage": row_storage(teacher)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("export", "run"))
    action = parser.parse_args().action
    torch.set_num_threads(8)
    export()
    if action == "run":
        run(freeze())
