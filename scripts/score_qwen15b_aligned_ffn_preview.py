"""Independently gate the non-bitwise FFN-aligned prefill option on the frozen 800 documents."""

import argparse
import csv
import fcntl
import os
from contextlib import ExitStack
from functools import partial
from pathlib import Path
from unittest.mock import patch

import torch

from drydistill.eval_data import sha256
from drydistill.eval_run import save
from drydistill.eval_score import score_task
from drydistill.qwen_rank128_compact_value import load_qwen_rank128_compact_value
from scripts import bench_qwen15b_value_ffn_capacity_runtime as runtime
from scripts.bench_qwen15b_value_ffn_aligned_prefill import AlignedTrunkWeights, REPORT as DEPLOYMENT

import confirm_qwen15b_rank128_ffn_calibrated as source
from report_query_frontier import relative, save as csv_save
from score_qwen15b_multilingual_ffn import SETTINGS, check_rows

REPORT = DEPLOYMENT / "strict_prefill_quality"
MAX_SAME_WEIGHT_PCT = 0.10


def freeze(device):
    source_lock = runtime.ROOT / "strict_prior_natural" / "protocol.json"
    stored = runtime.read(source_lock)
    known, fresh, history = source.archived.prepare()
    if known["exact_frozen_800_document_scope"] != stored["exact_frozen_800_document_scope"]:
        raise ValueError("Unexpected independent natural evaluation scope")
    doc_file = runtime.ROOT / "strict_prior_natural" / "per_document.csv"
    candidate = stored["candidate"]
    for name, file_hash in candidate["files"].items():
        runtime.verify(Path(candidate["path"])/name, file_hash)
    timing_receipt = DEPLOYMENT / "result.json"
    timing = runtime.read(timing_receipt)
    for case, result in timing["requests"].items():
        trace = runtime.read(DEPLOYMENT / f"{case}_details.json")
        if not trace["audits"]["ffn_aligned"]["same_ids"] or result["exact"]["ffn_aligned"]:
            raise ValueError("This route requires the recorded fixed-prompt greedy match with non-bitwise FFN arithmetic")
    pins = (Path(__file__), source_lock, doc_file, timing_receipt,
            Path("scripts/bench_qwen15b_value_ffn_aligned_prefill.py"))
    plan = {"device": str(device), "candidate": candidate, "sources": {str(p): sha256(p) for p in pins},
            "scope": "Optional FFN-only aligned execution for inputs longer than one token. The 800 original and "
                     "still-independent natural texts use the unchanged compact physical checkpoint, context and "
                     "BF16 loss computation. Require upper 95% bound <=2% relative to the full teacher and <=0.1% "
                     "relative to the same native BF16 checkpoint independently on all ten cohorts. "
                     "This is a prefill-quality check, not an assertion that logits are bitwise equal.",
            "same_weight_upper_pct": MAX_SAME_WEIGHT_PCT}
    REPORT.mkdir(exist_ok=True)
    lock = REPORT / "protocol.json"
    if lock.exists() and runtime.read(lock) != plan:
        raise ValueError("The aligned prefill quality gate changed")
    if not lock.exists():
        save(lock, plan)
    return plan, {**fresh, **history}, doc_file


@torch.inference_mode()
def run(device):
    plan, data, archived_csv = freeze(device)
    runtime.setup(device)
    model = load_qwen_rank128_compact_value(plan["candidate"]["path"], str(device))
    aligned = AlignedTrunkWeights(model)
    names = [name for name, (_m, family, _shape, _axis) in aligned.entries.items() if family == "ffn"]
    seen = {}

    def maybe_align(name, eager, hidden):
        if hidden.ndim == 3 and hidden.shape[1] > 1:
            seen[name] = seen.get(name, 0) + 1
            return aligned.apply(name, hidden)
        return eager(hidden)

    with archived_csv.open() as raw:
        prior = {(r["cohort"], r["id"]): r for r in csv.DictReader(raw)}
    per_doc, summary = [], []
    with ExitStack() as patches:
        for name in names:
            module = aligned.entries[name][0]
            patches.enter_context(patch.object(module, "forward", partial(maybe_align, name, module.forward)))
        for cohort, docs in source.evaluator.older.inputs(data).items():
            found = score_task(model, docs, SETTINGS["logits_chunk"], True)
            for column, label in (("candidate_nll", "native_same_weights"), ("teacher_nll", "teacher")):
                other = [{"id": r["id"], "tokens": int(prior[cohort, r["id"]]["tokens"]),
                          "nll": float(prior[cohort, r["id"]][column])} for r in found]
                check_rows(found, other)
                _, change, low, high = relative(found, other)
                summary.append({"cohort": cohort, "reference": label, "documents": len(found),
                                "step_pct": change, "lower_pct": low, "upper_pct": high})
            per_doc.extend({"cohort": cohort, **r} for r in found)
            print("Aligned FFN prefill quality", cohort, summary[-2:], flush=True)
            save(REPORT / "progress.json", {"summary": summary, "documents": len(per_doc)})
    if len(per_doc) != 800 or len(summary) != 20 or sorted(seen) != sorted(names):
        raise ValueError("Incomplete original evaluation or unused runtime substitutions")
    limits = {"native_same_weights": MAX_SAME_WEIGHT_PCT, "teacher": 2.0}
    missed = [s for s in summary if s["upper_pct"] > limits[s["reference"]]]
    csv_save(REPORT / "comparison.csv", summary)
    csv_save(REPORT / "per_document.csv", per_doc)
    save(REPORT / "result.json", {"protocol_sha256": sha256(REPORT/"protocol.json"), "passed": not missed,
        "misses": missed, "comparison": summary, "aligned_execution_calls": seen,
        "output_sha256": sha256(REPORT/"per_document.csv")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, default=6)
    args = parser.parse_args()
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
        parser.error("Use CUBLAS_WORKSPACE_CONFIG=:4096:8")
    with Path(f"/tmp/dry_disutil_20261218/cuda{args.gpu}.lease").open("r+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(torch.device(f"cuda:{args.gpu}"))
