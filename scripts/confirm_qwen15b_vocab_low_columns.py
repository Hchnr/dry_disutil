"""Run the original 800 natural documents and project utility for the low-column model."""

import argparse
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

import confirm_qwen15b_rank128_ffn_calibrated as gates
import score_qwen15b_vocab_low_columns as screen
from drydistill.eval_data import sha256

trial = screen.experiment
REPORT = trial.REPORT
OUT = REPORT / "strict_prior_natural"


def prepare():
    rule = screen.OUT
    decision = trial.read(rule/"decision.json")
    if not decision["passed_to_old_strict"] or any(
        decision[k]!=sha256(rule/f) for k,f in (("protocol_sha256","protocol.json"),("summary_sha256","summary.csv"))
    ):
        raise ValueError("The exact-vocabulary candidate did not clear the frozen independent gate")
    baseline = trial.read(trial.anchor.REPORT/"construction.json")
    source = trial.anchor.REPORT/"strict_prior_natural"
    ref = trial.read(source/"decision.json")
    if not ref["strict_all_ten_pass"] or any(
        ref[k]!=sha256(source/f) for k,f in (("protocol_sha256","protocol.json"),("summary_sha256","summary.csv"))
    ):
        raise ValueError("The qualified original 800-document archive changed")
    older,fresh,history = gates.archived.prepare()
    candidate = trial.read(REPORT/"construction.json")
    refs=(Path(__file__),Path(trial.__file__),REPORT/"construction.json",
          source/"protocol.json",source/"decision.json",source/"per_document.csv",
          rule/"decision.json",rule/"protocol.json",rule/"summary.csv")
    return {"candidate":candidate,"four_term":baseline,"complete_teacher":older["complete_teacher"],
            "exact_frozen_800_document_scope":older["exact_frozen_800_document_scope"],
            "reference_label":"qualified physical 3.080678% input complement",
            "source_sha256":{str(p):sha256(p) for p in refs},
            "original_gate":"All ten same-teacher paired PPL upper bounds at most two percent."},fresh,history


def model(args,role):
    return trial.native(args.device) if role==trial.ARM else gates.model_for(args,role)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("freeze","run","utility"))
    action=p.parse_args().action
    torch.set_float32_matmul_precision("highest")
    with patch.multiple(gates.evaluator,ARM=trial.ARM,FOUR=trial.anchor.REPORT,REPORT=REPORT,OUT=OUT,BASE=screen.BASE,
                        prepare=prepare,native=model):
        gates.evaluator.run(SimpleNamespace(action=action,work=trial.WORK,report=REPORT,device=trial.DEVICE))
