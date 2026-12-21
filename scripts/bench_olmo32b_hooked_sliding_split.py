"""Re-run the paired long-request study through the attention RoPE pre-hook."""

import argparse
import fcntl
import os
from pathlib import Path
from unittest.mock import patch

import bench_olmo32b_shared_sliding_bias as single
import bench_olmo32b_shared_sliding_bias_b2 as double
import torch
from olmo32b_hooked_sliding_split import HookedSlidingSplit

OUT = single.OUT / "native_hook_graph"


def run(out, batch, device):
    candidate = single if batch == 1 else double
    baseline_freeze = candidate.freeze

    def freeze(directory, accelerator):
        plan = baseline_freeze(directory, accelerator)
        sources = (Path(__file__), Path("scripts/olmo32b_hooked_sliding_split.py"),
                   Path("src/drydistill/olmo_rope.py"), single.OUT / "graph_arithmetic.json")
        plan["source_sha256"].update({str(p): single.shared.sha256(p) for p in sources})
        plan["scope"] += " The masked branch calls the native attention module, preserving its local RoPE " +                         "pre-hook before Q/K/V replay. The former direct block replay is excluded."
        single.shared.save(directory / "protocol.json", plan)
        return plan

    with patch.object(candidate, "SharedSlidingBias", HookedSlidingSplit), patch.object(candidate, "freeze", freeze):
        candidate.run(out, device)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=int, choices=(1, 2), required=True)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
        parser.error("Set CUBLAS_WORKSPACE_CONFIG=:4096:8")
    out = args.output or OUT / f"batch{args.batch}"
    out.mkdir(exist_ok=True, parents=True)
    with (single.base.ROOT.parent / f"cuda{args.gpu}.lease").open("r+") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(out, args.batch, torch.device(f"cuda:{args.gpu}"))
