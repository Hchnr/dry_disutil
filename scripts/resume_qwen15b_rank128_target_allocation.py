"""Evaluate the immutable allocation with path normalization for stored manifests."""

import argparse
from pathlib import Path
from unittest.mock import patch

import torch
import score_qwen15b_rank128_target_allocation as frozen
from score_qwen15b_vocab_subspace import read

from drydistill.eval_data import sha256
from drydistill.eval_run import save

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cuda:7",), default="cuda:7")
    parser.add_argument("--report", type=Path, default=frozen.REPORT)
    parser.add_argument("--work", type=Path, default=frozen.WORK)
    args = parser.parse_args()
    receipt = read(args.report / "construction.json")
    plan = args.report / "plan.json"
    if receipt["plan_sha256"] != sha256(plan):
        raise ValueError("Only resume an already verified fixed physical model")
    save(args.report / "evaluation_path_adapter.json", {
        "plan_sha256": sha256(plan),
        "construction_sha256": sha256(args.report / "construction.json"),
        "adapter_sha256": sha256(__file__),
        "scope": "Normalize stored string manifest paths to pathlib.Path before the existing read function. "
                 "No writes to the original frozen protocol, model, corpus or score semantics.",
    })
    torch.set_float32_matmul_precision("highest")
    args.action = "run"
    with patch.object(frozen, "read", lambda path: read(Path(path))):
        frozen.run(args)
