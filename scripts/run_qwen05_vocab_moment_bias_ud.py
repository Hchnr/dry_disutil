"""Provide the native vocabulary size to the frozen UD runner without editing it."""

import argparse

import torch

from scripts import confirm_qwen05_vocab_moment_bias_ud as frozen


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpu", type=int, default=5)
    args = p.parse_args()
    torch.set_num_threads(6)
    frozen.V = frozen.parent.V
    frozen.run(args.gpu)
