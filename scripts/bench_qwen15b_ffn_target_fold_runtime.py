"""Transfer the verified exact Qwen runtime to the independently qualified FFN132 fold."""

import argparse
import os
from contextlib import ExitStack
from itertools import permutations
from pathlib import Path
from statistics import median
from unittest.mock import patch

import torch

from bench_olmo_bpe_native import gpu_snapshot
from bench_qwen15b_compiled_subspace import parity, row_storage
from bench_qwen15b_vocab_runtime import interval
import bench_qwen15b_weight_parent_combined as inherited
from bench_qwen15b_weight_parent_runtime import check_parity
from compression_nll import load_checkpoint
from prepare_qwen15b_weight_parent_runtime import STATE
import score_qwen15b_ffn_target_fold as new
from score_qwen15b_rank512_fisher import check_files
from score_qwen15b_vocab_subspace import read
from verify_qwen15b_weight_parent_prefill_and_decode import trajectory

from drydistill.eval_data import sha256
from drydistill.eval_run import save
from drydistill.qwen_parent_prefill_input import parent_prefill_embeddings
from drydistill.qwen_parent_residual_input_batch2_kernel import FusedBatchTwoParentInput
from drydistill.qwen_parent_residual_input_kernel import FusedSingleTokenParentInput
from drydistill.qwen_parent_residual_kernel import FusedParentResidualOutput


REPORT = new.REPORT / "exact_combined_runtime"
LOCK = REPORT / "protocol.json"
OLD = inherited.REPORT / "protocol.json"
DEVICE = torch.device("cuda:0")
TIMED = ("b2_c4_ru_320_mixed", "b2_en_ru_320")
ROLES = ("teacher_a", "teacher_b", "student_native", "student_exact")
ORDERS = list(permutations(ROLES))
METRICS = ("ttft_ms", "wall_ms", "decode_ms_per_step", "ttft_cuda_ms", "cuda_ms")


def freeze():
    c = read(new.REPORT / "construction.json")
    proof = read(new.REPORT / "qualification_receipt.json")
    old = read(OLD)
    if not proof["original_utility_passes"] or proof["strict_panel_passes"] != 10 or c["parameters"] != proof["parameters"]:
        raise ValueError("The new checkpoint needs its own strict and original quality qualification")
    check_files(Path(c["path"]), c["files"])
    records = {x["name"]: x for x in old["cases"]}
    cases = [records[name] for name in (*TIMED, *(k for k in records if k not in TIMED))]
    current_vocab = read(Path(c["path"]) / "mapping.json")
    old_vocab = read(Path(old["student"]["path"]) / "mapping.json")
    if any(current_vocab[k] != old_vocab[k] for k in ("tail_to_prototype", "physical_size", "logical_size", "subspace_rank")):
        raise ValueError("The inherited runtime requires the identical logical and physical Qwen vocabulary")
    exact = current_vocab["physical_size"]
    rows = current_vocab["tail_to_prototype"]
    for case in cases:
        n = case["context"]
        request = case["request_ids"]
        low = [sum(rows[t] >= exact for t in seq[:n]) for seq in request]
        continuing = [sum(rows[t] >= exact for t in seq[n:]) for seq in request]
        if (len(request) != len(case["ids"]) or any(len(line) != n + 31 for line in request)
                or [r[:n] for r in request] != case["ids"] or low != case["low_rank_prefix_counts"]):
            raise ValueError("One inherited request changed its exact low-rank input or original IDs")
        if case["name"] == TIMED[0] and (low != [8, 0] or continuing != [1, 0] or case["timing_mode"] != "forced"):
            raise ValueError("Original mixed long B2 must really consume low-rank input and continuation")
    references = (Path(__file__), OLD, new.REPORT / "qualification_receipt.json", new.REPORT / "construction.json",
                  new.REPORT / "physical_fold_audit.json", Path(inherited.__file__), Path(new.__file__),
                  Path("scripts/verify_qwen15b_weight_parent_prefill_and_decode.py"),
                  Path("src/drydistill/qwen_parent_prefill_input.py"),
                  Path("src/drydistill/qwen_parent_residual_input_batch2_kernel.py"),
                  Path("src/drydistill/qwen_parent_residual_input_kernel.py"),
                  Path("src/drydistill/qwen_parent_residual_kernel.py"))
    result = {"student": c, "teacher": old["teacher"], "device": str(DEVICE), "cases": cases,
              "timing_cases": list(TIMED), "source_sha256": {str(p): sha256(p) for p in references},
              "runtime_head_cache": {"path": str(STATE), "sha256": sha256(STATE)},
              "workspace": old["workspace"], "bootstrap": old["bootstrap"], "generated": inherited.GENERATED,
              "timing_orders": [list(o) for o in ORDERS], "warmup_orders": [list(ORDERS[0]), list(ORDERS[-1])],
              "comparators": {"teacher_A/A": "Same unchanged native dense teacher in two slots; both receive exactly "
                                            "the same replayed per-model greedy or archived forced inputs.",
                              "student_native": "Entire native path of the NEW folded physical checkpoint.",
                              "student_exact": "Same NEW checkpoint, existing exact prefill host hint plus fused B2 "
                                               "decode lookup/output, no mathematical or FFN changes."},
              "timing_policy": "Original deterministic BF16 SDPA, same cuBLAS workspace and DynamicCache, four "
                               "task positions balanced through all 24 full permutations. Original genuine fixed 31-token "
                               "C4/RU continuation, and each model's actual greedy replay on other cases. Host first ID "
                               "delivery and remaining 31 predicted IDs delivered as the legacy complete-request boundary. "
                               "Exact arm CPU positions and index transfers are inside that boundary.",
              "gate": {"per_metric_teacher_AA_ci95_inside_symmetric_pct": 5,
                       "per_metric_exact_to_paired_mean_teacher_ci95_upper_pct": 5,
                       "metrics": ["ttft_ms", "wall_ms"],
                       "nonqualifying_AA": "Keep raw scores. Report an unqualified shared-load device comparison, "
                                          "not evidence of meeting or failing the +5% performance criterion."}}
    REPORT.mkdir(parents=True, exist_ok=True)
    if LOCK.exists() and read(LOCK) != result:
        raise ValueError("The newly qualified runtime test has a changed frozen protocol")
    if not LOCK.exists():
        save(LOCK, result)
    return result


def configure(plan):
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != plan["workspace"]:
        raise ValueError("The exact same deterministic cuBLAS workspace is required")
    torch.cuda.set_device(DEVICE)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")


def setup(plan):
    student = new.native(str(DEVICE))
    native_input, native_head = student.get_input_embeddings(), student.get_output_embeddings()
    exact_input = {1: FusedSingleTokenParentInput(native_input).eval(), 2: FusedBatchTwoParentInput(native_input).eval()}
    exact_head = FusedParentResidualOutput(native_head, True).eval()
    original_storage = row_storage(student)
    widths = [layer.mlp.gate_proj.out_features for layer in student.model.layers]
    config = read(Path(plan["student"]["path"]) / "config.json")
    if (widths != config["intermediate_sizes"] or sum(p.numel() for p in student.parameters()) != plan["student"]["parameters"]
            or student.config._attn_implementation != "sdpa" or student.dtype != torch.bfloat16):
        raise ValueError("Native exact-runtime verification did not preserve the newly qualified FFN widths")

    def apply(batch=None):
        student.set_input_embeddings(native_input if batch is None else exact_input[batch])
        student.set_output_embeddings(native_head if batch is None else exact_head)
        return student

    for batch in (1, 2):
        if row_storage(apply(batch)) != original_storage:
            raise ValueError("The inherited exact runtime introduced physical tensor storage")
    apply()
    return student, native_input, native_input.logical_rows.cpu().tolist(), apply, widths


def request(case):
    n = case["context"]
    ids = torch.tensor(case["request_ids"], device=DEVICE)
    return ids[:, :n].contiguous(), ids[:, n:].T.contiguous().unsqueeze(-1)


@torch.inference_mode()
def verify(plan):
    configure(plan)
    model, input_module, logical, apply, widths = setup(plan)
    out = {}
    for case in plan["cases"]:
        prefix, forced = request(case)
        outputs = {}
        embeddings = parent_prefill_embeddings(input_module, prefix, case["ids"], logical)
        for mode, steps in (("forced", forced), ("free", None)):
            baseline = trajectory(apply(), prefix, steps)
            checked = trajectory(apply(prefix.size(0)), prefix, steps, embeddings)
            outputs[mode] = parity(baseline, checked)
        out[case["name"]] = outputs
        print("New folded FFN exact precision", case["name"], {k: check_parity(v) for k, v in outputs.items()}, flush=True)
    passed = all(check_parity(m) for arms in out.values() for m in arms.values())
    save(REPORT / "exactness.json", {"protocol_sha256": sha256(LOCK), "passed": passed,
         "student_weight_sha256": plan["student"]["files"]["model.safetensors"], "native_FFN_widths": widths,
         "native_parameter_count": sum(v.numel() for v in model.parameters()), "proof": out,
         "GPU_snapshot": gpu_snapshot(DEVICE)})
    if not passed:
        raise ValueError("An inherited optimized path failed BF16, ID, or valid dynamic-cache parity on new weights")


@torch.inference_mode()
def timed(plan):
    configure(plan)
    exactness = read(REPORT / "exactness.json")
    if not exactness["passed"] or exactness["protocol_sha256"] != sha256(LOCK):
        raise ValueError("Prior new-weight exactness must be verified before timing")
    teacher_path = Path(plan["teacher"]["path"])
    check_files(teacher_path, plan["teacher"]["sha256"])
    teacher = load_checkpoint(teacher_path, str(DEVICE))
    if (sum(p.numel() for p in teacher.parameters()) != plan["teacher"]["parameters"]
            or teacher.config._attn_implementation != "sdpa" or teacher.dtype != torch.bfloat16):
        raise ValueError("The benchmark did not load the original dense teacher under the same policy")
    student, input_module, logical, apply, widths = setup(plan)
    progress, completed = REPORT / "timing_progress.json", []
    for case in plan["cases"]:
        if case["name"] not in plan["timing_cases"]:
            continue
        prefix, archived = request(case)
        fixed = archived if case["timing_mode"] == "forced" else None
        reference = trajectory(apply(), prefix, fixed)
        teacher_ref = trajectory(teacher, prefix, fixed)
        optimized = trajectory(apply(prefix.size(0)), prefix, fixed,
                               parent_prefill_embeddings(input_module, prefix, case["ids"], logical))
        proof = {"new_runtime_timed_trace": parity(reference, optimized),
                 "teacher_AA_trace": parity(teacher_ref, trajectory(teacher, prefix, fixed))}
        if not all(check_parity(v) for v in proof.values()):
            raise ValueError("The timed traces no longer reproduce the actual CUDA0 model")
        replay, expected = {}, {}
        for role in ROLES:
            trace = teacher_ref if role.startswith("teacher") else reference
            replay[role] = fixed if fixed is not None else trace[1][:-1].contiguous()
            expected[role] = trace[1].flatten().tolist()
        low = {role: [sum(logical[token] >= input_module.weight.size(0) for token in line)
                      for line in steps.reshape(len(steps), prefix.size(0)).T.tolist()] for role, steps in replay.items()}
        if case["name"] == TIMED[0] and any(x != [1, 0] for x in low.values()):
            raise ValueError("The original real mixed continuation disappeared from the timed requests")
        del teacher_ref, reference, optimized
        rows, start = [], gpu_snapshot(DEVICE)
        with patch.object(inherited, "DEVICE", DEVICE):
            for k, order in enumerate([*plan["warmup_orders"], *plan["timing_orders"]]):
                values = {}
                for arm in order:
                    target = teacher if arm.startswith("teacher") else apply(prefix.size(0) if arm == "student_exact" else None)
                    prefill_module = input_module if arm == "student_exact" else None
                    values[arm] = inherited.measure(target, prefix, replay[arm], case["ids"], prefill_module, logical)
                    if values[arm]["ids"] != expected[arm]:
                        raise ValueError(f"A timed request delivered different token IDs in {arm}")
                if k >= len(plan["warmup_orders"]):
                    rows.append({"order": order, "values": values})
                    save(progress, {"case": case["name"], "rows": rows, "already_completed": [r["case"] for r in completed],
                                    "protocol_sha256": sha256(LOCK)})
                    print("New exact long B2", case["name"], len(rows),
                          {k: round(v["wall_ms"], 2) for k, v in values.items()}, flush=True)
        comparisons, qualified = {}, {}
        for metric in METRICS:
            def sample(num, denom):
                return [100 * (num(row["values"]) / denom(row["values"]) - 1) for row in rows]

            a = lambda values: values["teacher_a"][metric]
            b = lambda values: values["teacher_b"][metric]
            exact = lambda values: values["student_exact"][metric]
            native = lambda values: values["student_native"][metric]

            def summarize(values):
                return {"median_pct": median(values), "ci95_pct": interval(values, plan["bootstrap"])}

            comparisons[metric] = {"teacher_A_vs_B": summarize(sample(a, b)),
                                   "new_exact_vs_teacher_paired_mean": summarize(sample(exact, lambda ds: (a(ds) + b(ds)) / 2)),
                                   "new_native_vs_teacher_paired_mean": summarize(sample(native, lambda ds: (a(ds) + b(ds)) / 2)),
                                   "new_exact_vs_new_native": summarize(sample(exact, native))}
            if metric in plan["gate"]["metrics"]:
                alo, ahi = comparisons[metric]["teacher_A_vs_B"]["ci95_pct"]
                bound = plan["gate"]["per_metric_teacher_AA_ci95_inside_symmetric_pct"]
                valid = -bound <= alo <= ahi <= bound
                upper = comparisons[metric]["new_exact_vs_teacher_paired_mean"]["ci95_pct"][1]
                qualified[metric] = {"teacher_AA_qualified": valid, "exact_vs_teacher_upper_pct": upper,
                                     "passed": upper <= plan["gate"]["per_metric_exact_to_paired_mean_teacher_ci95_upper_pct"]
                                               if valid else None}
        completed.append({"case": case["name"], "B": case["batch"], "prefix_tokens_per_request": case["context"],
                          "timing_mode": case["timing_mode"], "low_rank_prefix_counts": case["low_rank_prefix_counts"],
                          "continuation_mapping_to_low_rank": low, "proof": proof, "GPU_before": start,
                          "GPU_after": gpu_snapshot(DEVICE), "rows": rows, "comparisons": comparisons, "gate": qualified})
        save(REPORT / "timing_result.json", {"protocol_sha256": sha256(LOCK), "exactness_sha256": sha256(REPORT / "exactness.json"),
             "physical_storage_bytes": {"teacher": row_storage(teacher), "student": row_storage(student)},
             "all_cases_complete": len(completed) == len(plan["timing_cases"]), "cases": completed})
        print("New exact B2 timing decision", case["name"], qualified, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("verify", "timing"))
    args = parser.parse_args()
    torch.set_num_threads(8)
    plan = freeze()
    verify(plan) if args.action == "verify" else timed(plan)
