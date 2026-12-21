"""Evaluate the unchanged strict and original utility gates on the input-only overlay."""

import argparse
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

import confirm_qwen15b_rank128_ffn_calibrated as prior
import score_qwen15b_ffn_input_complement as experiment

from drydistill.eval_data import sha256

REPORT = experiment.REPORT
OUT = REPORT / "strict_prior_natural"


def prepare():
    with patch.multiple(prior, experiment=experiment, REPORT=REPORT):
        plan, fresh, historical = prior.prepare()
    plan["source_sha256"][str(Path(__file__))] = sha256(Path(__file__))
    return plan, fresh, historical


def native(args, role):
    return experiment.native(args.device) if role == experiment.ARM else prior.model_for(args, role)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "run", "utility"))
    action = parser.parse_args().action
    torch.set_num_threads(8)
    torch.set_float32_matmul_precision("highest")
    with patch.multiple(prior.evaluator, ARM=experiment.ARM, FOUR=experiment.ANCHOR, REPORT=REPORT, OUT=OUT,
                        BASE=experiment.screen.BASE, prepare=prepare, native=native):
        prior.evaluator.run(SimpleNamespace(action=action, work=experiment.WORK, report=REPORT,
                                            device=experiment.DEVICE))
