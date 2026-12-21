"""Apply original strict and utility protocols after the joint candidate's fresh gate."""

import argparse
from types import SimpleNamespace
from unittest.mock import patch

import torch

import confirm_qwen15b_vocab_low_columns as shared
import score_qwen15b_vocab_joint_columns as current

trial=current.trial


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("freeze","run","utility"))
    action=parser.parse_args().action
    torch.set_float32_matmul_precision("highest")
    with patch.multiple(shared,trial=trial,screen=current,REPORT=trial.REPORT,OUT=trial.REPORT/"strict_prior_natural"):
        with patch.multiple(shared.gates.evaluator,ARM=trial.ARM,FOUR=trial.anchor.REPORT,REPORT=trial.REPORT,
                            OUT=shared.OUT,BASE=current.BASE,prepare=shared.prepare,native=shared.model):
            shared.gates.evaluator.run(SimpleNamespace(action=action,work=trial.WORK,report=trial.REPORT,device=trial.DEVICE))
