"""Replay the fixed eight-term model on the established ten-cohort strict check."""

import argparse
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

import confirm_qwen15b_six_term_tail_prior_natural as evaluator
from export_qwen15b_eight_term_tail_residual import ARM, REPORT, SIX, WORK
from export_qwen15b_six_term_tail_residual import ARM as BASE
from score_qwen15b_vocab_subspace import model_for, read

from drydistill.eval_data import sha256
from drydistill.qwen_eight_term_tail_residual import restore_eight_term_tail


OUT = REPORT / "strict_prior_natural"
SOURCE = SIX / "strict_prior_natural"
FRESH = REPORT / "fresh_natural_tail"
six_original_prepare = evaluator.prepare
six_original_four = evaluator.FOUR


def prepare():
    recent = read(FRESH / "decision.json")
    if (not recent["admitted_for_follow_up"]
            or recent["summary_sha256"] != sha256(FRESH / "summary.csv")
            or recent["protocol_sha256"] != sha256(FRESH / "protocol.json")):
        raise ValueError("The fixed eight-term fresh primary gate did not admit the older confirmation")
    with patch.multiple(evaluator, FOUR=six_original_four, REPORT=SIX):
        six_plan, fresh, historical = six_original_prepare()
    if read(SOURCE / "protocol.json") != six_plan:
        raise ValueError("The older 800 documents do not reproduce the six-term lock")
    old_result = read(SOURCE / "decision.json")
    if (old_result["protocol_sha256"] != sha256(SOURCE / "protocol.json")
            or old_result["summary_sha256"] != sha256(SOURCE / "summary.csv")):
        raise ValueError("The archived six-term teacher comparison differs from its original receipt")
    candidate = read(REPORT / "construction.json")
    baseline = read(SIX / "construction.json")
    six_factor = Path(baseline["path"]) / "vocabulary.safetensors"
    if (baseline != six_plan["candidate"] or candidate["parameters"] != baseline["parameters"]
            or candidate["same_persistent_factor_size_bytes"] != six_factor.stat().st_size):
        raise ValueError("The comparison is no longer physically matched")
    evidence = (
        Path(__file__), Path(evaluator.__file__), Path(evaluator.older.__file__),
        REPORT / "construction.json", SIX / "construction.json", FRESH / "decision.json",
        FRESH / "summary.csv", FRESH / "protocol.json", SOURCE / "protocol.json", SOURCE / "decision.json",
        SOURCE / "per_document.csv", Path("src/drydistill/qwen_eight_term_tail_residual.py"),
        Path("src/drydistill/eval_score.py"),
    )
    return {
        "candidate": candidate,
        "four_term": baseline,
        "reference_label": "archived fixed six-term anchor; four_term is the evaluator's existing comparison slot",
        "complete_teacher": six_plan["complete_teacher"],
        "exact_frozen_800_document_scope": six_plan["exact_frozen_800_document_scope"],
        "current_runtime_buffer_bytes": candidate["native_output_cache_bytes"],
        "source_sha256": {str(p): sha256(p) for p in evidence},
        "original_gate": "Every full-doc teacher PPL paired upper ≤+2% across all ten original cohorts."
                         " No model or document changes based on scores.",
        "matched_exposure": "Earlier archived article exposure retained; no cohort retuning.",
    }, fresh, historical


def native(args, role):
    net = model_for(args, role)
    if role == ARM:
        net = restore_eight_term_tail(net, read(REPORT / "construction.json")["cpu_dictionary_sha256"])
    return net


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "run", "utility"))
    args = parser.parse_args()
    torch.set_float32_matmul_precision("highest")
    with patch.multiple(evaluator, ARM=ARM, FOUR=SIX, REPORT=REPORT, OUT=OUT, BASE=BASE, prepare=prepare, native=native):
        evaluator.run(SimpleNamespace(action=args.action, work=WORK, report=REPORT, device="cuda:7"))
