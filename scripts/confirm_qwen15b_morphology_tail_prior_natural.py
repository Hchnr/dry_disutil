"""Retest the same morphology artifact on the unchanged ten historical cohorts."""

import argparse
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

import confirm_qwen15b_eight_term_tail_prior_natural as earlier
import confirm_qwen15b_six_term_tail_prior_natural as evaluator
from export_qwen15b_eight_term_tail_residual import ARM as BASE
from export_qwen15b_morphology_tail_residual import ARM, EIGHT, REPORT, WORK
from score_qwen15b_morphology_tail_natural import restore
from score_qwen15b_vocab_subspace import model_for, read

from drydistill.eval_data import sha256


OUT = REPORT / "strict_prior_natural"
SOURCE = EIGHT / "strict_prior_natural"
FRESH = REPORT / "fresh_natural_tail"


def prepare():
    gate = read(FRESH / "decision.json")
    if (not gate["admitted_for_follow_up"] or gate["summary_sha256"] != sha256(FRESH / "summary.csv")
            or gate["protocol_sha256"] != sha256(FRESH / "protocol.json")):
        raise ValueError("The frozen parent-morphology model did not meet the fresh gate")
    old, fresh, historical = earlier.prepare()
    archive = read(SOURCE / "decision.json")
    if (read(SOURCE / "protocol.json") != old or archive["protocol_sha256"] != sha256(SOURCE / "protocol.json")
            or archive["summary_sha256"] != sha256(SOURCE / "summary.csv")):
        raise ValueError("The earlier strict eight-term and teacher replay differs from its frozen receipt")
    candidate = read(REPORT / "construction.json")
    baseline = read(EIGHT / "construction.json")
    if (baseline != old["candidate"] or candidate["parameters"] != baseline["parameters"]
            or candidate["same_persistent_factor_size_bytes"] != baseline["same_persistent_factor_size_bytes"]):
        raise ValueError("The strict parent-morphology comparison is no longer physically matched")
    refs = (Path(__file__), Path(earlier.__file__), Path(evaluator.__file__), REPORT / "construction.json",
            EIGHT / "construction.json", FRESH / "protocol.json", FRESH / "summary.csv", FRESH / "decision.json",
            SOURCE / "protocol.json", SOURCE / "decision.json", SOURCE / "per_document.csv",
            Path("src/drydistill/qwen_morphology_tail_residual.py"), Path("src/drydistill/eval_score.py"))
    return {"candidate": candidate, "four_term": baseline,
            "reference_label": "archived fixed eight-term anchor in the existing evaluator comparison slot",
            "complete_teacher": old["complete_teacher"], "exact_frozen_800_document_scope": old["exact_frozen_800_document_scope"],
            "current_runtime_buffer_bytes": candidate["native_output_cache_bytes"],
            "source_sha256": {str(p): sha256(p) for p in refs},
            "original_gate": "All ten full-document teacher paired PPL upper bounds at most +2%. Same inputs, no reselection.",
            "matched_exposure": "Older frozen approximate-token partitions kept; parent exposure measured in the new mechanism cohort."}, fresh, historical


def native(args, role):
    return restore(model_for(args, role)) if role == ARM else model_for(args, role)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "run", "utility"))
    args = parser.parse_args()
    torch.set_float32_matmul_precision("highest")
    with patch.multiple(evaluator, ARM=ARM, FOUR=EIGHT, REPORT=REPORT, OUT=OUT, BASE=BASE, prepare=prepare, native=native):
        evaluator.run(SimpleNamespace(action=args.action, work=WORK, report=REPORT, device="cuda:7"))
