"""Replay archived strictly gated Qwen quality for the single calibrated FFN checkpoint."""

import argparse
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

import confirm_qwen15b_six_term_tail_prior_natural as evaluator
import confirm_qwen15b_weight_parent_tail_prior_natural as archived
import score_qwen15b_rank128_ffn_calibrated as experiment
from score_qwen15b_vocab_subspace import model_for, read

from drydistill.eval_data import sha256

REPORT = experiment.REPORT
OUT = REPORT / "strict_prior_natural"
SOURCE = experiment.ANCHOR / "strict_prior_natural"


def prepare():
    screen = experiment.OUT
    gate = read(screen / "decision.json")
    if (not gate["passed_to_old_strict"] or gate["summary_sha256"] != sha256(screen / "summary.csv")
            or gate["protocol_sha256"] != sha256(screen / "protocol.json")):
        raise ValueError("The calibrated physical candidate was rejected by the frozen fresh screen")
    prior, fresh, historical = archived.prepare()
    known = read(SOURCE / "decision.json")
    if (not known["strict_all_ten_pass"] or read(SOURCE / "protocol.json") != prior
            or known["protocol_sha256"] != sha256(SOURCE / "protocol.json")
            or known["summary_sha256"] != sha256(SOURCE / "summary.csv")):
        raise ValueError("The qualified-rank128 and dense teacher archives no longer reproduce")
    candidate = read(REPORT / "construction.json")
    baseline = read(experiment.ANCHOR / "construction.json")
    plan = read(REPORT / "plan.json")
    files, old = candidate["files"], baseline["files"]
    if (candidate["parameters"] != baseline["parameters"] - plan["additional_parameters_removed"]
            or files["vocabulary.safetensors"] != old["vocabulary.safetensors"]
            or files["tokenizer.json"] != old["tokenizer.json"]
            or files["model.safetensors"] == old["model.safetensors"]):
        raise ValueError("The physical budget, tokenizer, or vocabulary differs from the frozen FFN experiment")
    refs = (Path(__file__), Path(experiment.__file__), Path(archived.__file__), Path(evaluator.__file__),
            REPORT / "construction.json", experiment.ANCHOR / "construction.json",
            screen / "decision.json", screen / "protocol.json", screen / "summary.csv",
            SOURCE / "protocol.json", SOURCE / "decision.json", SOURCE / "per_document.csv")
    return {"candidate": candidate, "four_term": baseline, "reference_label": "qualified rank128 anchor",
            "complete_teacher": prior["complete_teacher"], "exact_frozen_800_document_scope": prior["exact_frozen_800_document_scope"],
            "source_sha256": {str(p): sha256(p) for p in refs},
            "original_gate": "All ten complete-teacher paired PPL upper limits at most +2%."}, fresh, historical


def native(args, role):
    return experiment.native(args.device) if role == experiment.ARM else model_for(args, role)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "run", "utility"))
    action = parser.parse_args().action
    torch.set_float32_matmul_precision("highest")
    with patch.multiple(evaluator, ARM=experiment.ARM, FOUR=experiment.ANCHOR, REPORT=REPORT, OUT=OUT,
                        BASE=experiment.screen.BASE, prepare=prepare, native=native):
        evaluator.run(SimpleNamespace(action=action, work=experiment.WORK, report=REPORT, device=experiment.DEVICE))
