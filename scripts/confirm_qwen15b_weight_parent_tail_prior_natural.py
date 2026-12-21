"""Retest the fixed weight-parent artifact on the unchanged ten strict cohorts."""

import argparse
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

import confirm_qwen15b_morphology_tail_prior_natural as earlier
import confirm_qwen15b_six_term_tail_prior_natural as evaluator
from export_qwen15b_morphology_tail_residual import ARM as BASE, REPORT as LEGACY
from export_qwen15b_weight_parent_tail_residual import ARM, REPORT, WORK
from score_qwen15b_vocab_subspace import model_for, read
from score_qwen15b_weight_parent_tail_natural import restore

from drydistill.eval_data import sha256


OUT = REPORT / "strict_prior_natural"
SOURCE = LEGACY / "strict_prior_natural"
FRESH = REPORT / "fresh_natural_tail"


def prepare():
    gate = read(FRESH / "decision.json")
    if (not gate["admitted_for_follow_up"] or gate["summary_sha256"] != sha256(FRESH / "summary.csv")
            or gate["protocol_sha256"] != sha256(FRESH / "protocol.json")):
        raise ValueError("The one weight-parent artifact was not admitted by the frozen fresh exposure experiment")
    known, fresh, history = earlier.prepare()
    archive = read(SOURCE / "decision.json")
    if (read(SOURCE / "protocol.json") != known or archive["protocol_sha256"] != sha256(SOURCE / "protocol.json")
            or archive["summary_sha256"] != sha256(SOURCE / "summary.csv")):
        raise ValueError("The frozen original morphology and teacher archive did not reproduce")
    candidate = read(REPORT / "construction.json")
    baseline = read(LEGACY / "construction.json")
    if (baseline != known["candidate"] or candidate["parameters"] != baseline["parameters"]
            or candidate["same_persistent_factor_size_bytes"] != baseline["same_persistent_factor_size_bytes"]):
        raise ValueError("The same-checkpoint physical budgets stopped matching")
    refs = (Path(__file__), Path(earlier.__file__), Path(evaluator.__file__), REPORT / "construction.json", LEGACY / "construction.json",
            FRESH / "protocol.json", FRESH / "summary.csv", FRESH / "decision.json", SOURCE / "protocol.json", SOURCE / "decision.json",
            SOURCE / "per_document.csv", Path("src/drydistill/qwen_weight_parent_tail_residual.py"), Path("src/drydistill/eval_score.py"))
    return {"candidate": candidate, "four_term": baseline, "reference_label": "prior lexical morphology in the shared evaluator control slot",
            "complete_teacher": known["complete_teacher"], "exact_frozen_800_document_scope": known["exact_frozen_800_document_scope"],
            "current_runtime_buffer_bytes": candidate["native_output_cache_bytes"], "source_sha256": {str(p): sha256(p) for p in refs},
            "original_gate": "All ten full-document paired PPL upper bounds versus complete teacher at most +2% using the same inputs.",
            "matched_exposure": "Original approximate-row partitions only. No candidate choice or updated dataset."}, fresh, history


def native(args, role):
    model = model_for(args, role)
    return restore(model) if role == ARM else model


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "run", "utility"))
    args = parser.parse_args()
    torch.set_float32_matmul_precision("highest")
    with patch.multiple(evaluator, ARM=ARM, FOUR=LEGACY, REPORT=REPORT, OUT=OUT, BASE=BASE, prepare=prepare, native=native):
        evaluator.run(SimpleNamespace(action=args.action, work=WORK, report=REPORT, device="cuda:7"))
