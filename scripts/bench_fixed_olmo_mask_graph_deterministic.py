"""Repeat the fixed checkpoint timing with a deterministic CUDA workspace."""

import argparse
import json
import os
from pathlib import Path

import torch

from bench_fixed_olmo_mask_graph import run
from drydistill.single_export import file_hash
from drydistill.single_probe import dump


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:2", choices=("cuda:2", "cuda:3"))
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    workspace = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
    if workspace != ":4096:8":
        parser.error("Set CUBLAS_WORKSPACE_CONFIG=:4096:8 before initializing CUDA")
    torch.use_deterministic_algorithms(True)
    started_new = not args.output.exists()
    try:
        run(args.device, args.output)
    finally:
        if started_new and args.output.exists():
            result = json.loads(args.output.read_text())
            result["deterministic"] = {
                "torch_deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
                "cublas_workspace_config": workspace, "wrapper_sha256": file_hash(Path(__file__)),
            }
            dump(args.output, result)
