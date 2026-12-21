"""Reuse the verified full-ID native loader checks for the new physical basis."""

import argparse

import torch

from scripts import eval_qwen05_readout_metric_residual as experiment


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, default=5)
    args = parser.parse_args()
    torch.set_num_threads(6)
    experiment.ascii_cal.ROOT = experiment.ROOT
    experiment.ascii_cal.CANDIDATE = experiment.CANDIDATE
    experiment.ascii_cal.probe(args.gpu)
