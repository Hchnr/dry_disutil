"""Replay original strict ten cohorts only after the fixed rank96 fresh capacity screen passes."""

import argparse
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

import confirm_qwen15b_six_term_tail_prior_natural as evaluator
import confirm_qwen15b_weight_parent_tail_prior_natural as earlier
from export_qwen15b_rank96_weight_parent import ANCHOR, ARM, REPORT, WORK, load_native
from score_qwen15b_rank96_weight_parent import BASE, OUT as SCREEN
from score_qwen15b_vocab_subspace import model_for, read

from drydistill.eval_data import sha256


OUT = REPORT / "strict_prior_natural"
SOURCE = ANCHOR / "strict_prior_natural"


def prepare():
    gate = read(SCREEN / "decision.json")
    if (not gate["passed_to_old_strict"] or gate["summary_sha256"] != sha256(SCREEN / "summary.csv")
            or gate["protocol_sha256"] != sha256(SCREEN / "protocol.json")):
        raise ValueError("The single rank96 physical model was not admitted by the frozen independent capacity screen")
    original, fresh, historical = earlier.prepare()
    known = read(SOURCE / "decision.json")
    if (not known["strict_all_ten_pass"] or read(SOURCE / "protocol.json") != original
            or known["protocol_sha256"] != sha256(SOURCE / "protocol.json") or known["summary_sha256"] != sha256(SOURCE / "summary.csv")):
        raise ValueError("The original full teacher and qualified rank128 archive no longer match")
    candidate, baseline = read(REPORT / "construction.json"), read(ANCHOR / "construction.json")
    frozen = read(REPORT / "plan.json")
    if (candidate["parameters"] != baseline["parameters"] - frozen["additional_parameters_removed"]
            or candidate["files"]["model.safetensors"] != baseline["files"]["model.safetensors"]):
        raise ValueError("Physical rank96 did not reduce the prescribed capacity while keeping FFN and exact weights")
    refs = (Path(__file__), Path(earlier.__file__), Path(evaluator.__file__), REPORT / "construction.json", ANCHOR / "construction.json",
            SCREEN / "decision.json", SCREEN / "protocol.json", SCREEN / "summary.csv",
            SOURCE / "protocol.json", SOURCE / "decision.json", SOURCE / "per_document.csv")
    return {"candidate": candidate, "four_term": baseline, "reference_label": "strictly qualified rank128 in the common evaluator slot",
            "complete_teacher": original["complete_teacher"], "exact_frozen_800_document_scope": original["exact_frozen_800_document_scope"],
            "source_sha256": {str(p): sha256(p) for p in refs},
            "original_gate": "All original ten complete-teacher paired PPL upper bounds at most +2%."}, fresh, historical


def native(args, role):
    return load_native(args.device) if role == ARM else model_for(args, role)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "run", "utility"))
    args = parser.parse_args()
    torch.set_float32_matmul_precision("highest")
    with patch.multiple(evaluator, ARM=ARM, FOUR=ANCHOR, REPORT=REPORT, OUT=OUT, BASE=BASE, prepare=prepare, native=native):
        evaluator.run(SimpleNamespace(action=args.action, work=WORK, report=REPORT, device="cuda:7"))
