"""Seal the completed first runtime case and execute only the unmeasured second case."""

import argparse
import gc
import shutil
from pathlib import Path
from statistics import median
from unittest.mock import patch

import torch

import bench_qwen15b_ffn_target_fold_runtime as original
from bench_qwen15b_compiled_subspace import parity
from bench_qwen15b_vocab_runtime import interval
from bench_qwen15b_weight_parent_runtime import check_parity
from compression_nll import load_checkpoint
from score_qwen15b_rank512_fisher import check_files
from score_qwen15b_vocab_subspace import read
from verify_qwen15b_weight_parent_prefill_and_decode import trajectory

from drydistill.eval_data import sha256
from drydistill.eval_run import save

REPORT = original.REPORT
CONTINUATION = REPORT / "remaining_b2_en_ru_320"
LOST_RESULT = REPORT / "mixed_complete_raw.json"


def summarize(plan, sample, field):
    def differences(num, denom):
        return [100 * (num(row["values"]) / denom(row["values"]) - 1) for row in sample["rows"]]

    def summarize_pair(num, denom):
        delta = differences(num, denom)
        return {"median_pct": median(delta), "ci95_pct": interval(delta, plan["bootstrap"])}

    a = lambda row: row["teacher_a"][field]
    b = lambda row: row["teacher_b"][field]
    exact = lambda row: row["student_exact"][field]
    native = lambda row: row["student_native"][field]
    return {"teacher_A_vs_B": summarize_pair(a, b),
            "new_exact_vs_teacher_paired_mean": summarize_pair(exact, lambda v: (a(v) + b(v)) / 2),
            "new_native_vs_teacher_paired_mean": summarize_pair(native, lambda v: (a(v) + b(v)) / 2),
            "new_exact_vs_new_native": summarize_pair(exact, native)}


def recover(plan):
    current = REPORT / "timing_progress.json"
    if not LOST_RESULT.exists():
        shutil.copyfile(current, LOST_RESULT)
    raw = read(LOST_RESULT)
    locked = sha256(original.LOCK)
    if (raw["case"] != original.TIMED[0] or raw["already_completed"] or raw["protocol_sha256"] != locked
            or [row["order"] for row in raw["rows"]] != plan["timing_orders"]):
        raise ValueError("The completed mixed-request raw archive does not reproduce all 24 frozen rounds")
    exactness = read(REPORT / "exactness.json")
    proof = exactness["proof"][raw["case"]]["forced"]
    if (exactness["protocol_sha256"] != locked or not check_parity(proof)
            or any(any(row["values"][role]["ids"] != proof["native_ids"] for role in ("student_native", "student_exact"))
                   for row in raw["rows"])):
        raise ValueError("The original mixed B2 times did not deliver the newly verified student's native IDs")
    comparisons = {field: summarize(plan, raw, field) for field in original.METRICS}
    qualified = {}
    for field in plan["gate"]["metrics"]:
        lo, hi = comparisons[field]["teacher_A_vs_B"]["ci95_pct"]
        bound = plan["gate"]["per_metric_teacher_AA_ci95_inside_symmetric_pct"]
        aa = -bound <= lo <= hi <= bound
        upper = comparisons[field]["new_exact_vs_teacher_paired_mean"]["ci95_pct"][1]
        qualified[field] = {"teacher_AA_qualified": aa, "exact_vs_teacher_upper_pct": upper,
                            "passed": upper <= plan["gate"]["per_metric_exact_to_paired_mean_teacher_ci95_upper_pct"]
                                      if aa else None}
    return raw, proof, comparisons, qualified


@torch.inference_mode()
def recheck_teacher(plan, raw):
    path = Path(plan["teacher"]["path"])
    check_files(path, plan["teacher"]["sha256"])
    teacher = load_checkpoint(path, str(original.DEVICE))
    case = next(case for case in plan["cases"] if case["name"] == raw["case"])
    prefix, suffix = original.request(case)
    a, b = trajectory(teacher, prefix, suffix), trajectory(teacher, prefix, suffix)
    proof = parity(a, b)
    if not check_parity(proof) or any(
            row["values"][arm]["ids"] != proof["native_ids"] for row in raw["rows"] for arm in ("teacher_a", "teacher_b")):
        raise ValueError("Post-recovery independent teacher A/A does not reproduce original measured IDs")
    return proof


def resume(plan):
    original.configure(plan)
    raw, precision, comparisons, gate = recover(plan)
    report_name = REPORT / "timing_result.json"
    if report_name.exists():
        raise FileExistsError(report_name)
    verification_path = REPORT / "mixed_recovery_result.json"
    teacher = recheck_teacher(plan, raw)
    gc.collect()
    torch.cuda.empty_cache()
    case = next(case for case in plan["cases"] if case["name"] == raw["case"])
    first = {"case": raw["case"], "B": len(case["ids"]), "prefix_tokens_per_request": case["context"],
             "timing_mode": case["timing_mode"], "low_rank_prefix_counts": case["low_rank_prefix_counts"],
             "continuation_mapping_to_low_rank": {arm: case["archived_forced_low_rank_counts"] for arm in original.ROLES},
             "proof": {"new_runtime_timed_trace": precision, "teacher_AA_trace_reverified_after_raw_run": teacher},
             "rows": raw["rows"], "comparisons": comparisons, "gate": gate,
             "GPU_snapshot_after_recovery": original.gpu_snapshot(original.DEVICE),
             "recovery_note": "All measured rounds preceded the missing archived batch-field summary error. "
                              "Raw orders, timings and delivered IDs are unchanged. The mixed before/after telemetry "
                              "held in process memory was unavailable after the error. Exactness-stage and post-recovery "
                              "snapshots are available. No measured requests in this case were repeated."}
    save(verification_path, first)
    print("Recovered fixed mixed-B2 gate without new measured samples", gate, flush=True)
    CONTINUATION.mkdir(exist_ok=True)
    shutil.copyfile(REPORT / "exactness.json", CONTINUATION / "exactness.json")
    cases = [{**c, "batch": len(c["ids"])} for c in plan["cases"]]
    with patch.object(original, "REPORT", CONTINUATION):
        original.timed({**plan, "cases": cases, "timing_cases": list(original.TIMED[1:])})
    tail = read(CONTINUATION / "timing_result.json")
    if (not tail["all_cases_complete"] or len(tail["cases"]) != 1 or tail["cases"][0]["case"] != original.TIMED[1]
            or tail["protocol_sha256"] != sha256(original.LOCK)):
        raise ValueError("The second long B2 did not close its original planned orders")
    save(report_name, {"protocol_sha256": sha256(original.LOCK), "exactness_sha256": sha256(REPORT / "exactness.json"),
                       "recovery_source_sha256": sha256(Path(__file__)), "completed_mixed_raw_sha256": sha256(LOST_RESULT),
                       "unchanged_second_raw_result_sha256": sha256(CONTINUATION / "timing_result.json"),
                       "physical_storage_bytes": tail["physical_storage_bytes"],
                       "all_cases_complete": True, "cases": [first, tail["cases"][0]]})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run",))
    parser.parse_args()
    torch.set_num_threads(8)
    resume(original.freeze())
