"""Read out the shipped CUTLASS K-partition boundaries with BF16 midpoint inputs."""

import argparse
import fcntl
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from drydistill.eval_data import sha256
from drydistill.eval_run import save

ROOT = Path("reports/query_compact/olmo3_vocab_paired_parent/real_attention_swap/"
            "matched_b2_odd_k_segment_replay")
LOCK = ROOT / "boundary_protocol.json"
SOURCE = ROOT.parent / "matched_b2_long_first_batch_profile/qk_dispatch/c4_gpu3.json"
WIDTHS = (927, 2835, 2279)
GPU = 5
M, K = 2560, 4096


def freeze():
    plan = {"sources": {str(p): sha256(p) for p in (Path(__file__), SOURCE)}, "widths": list(WIDTHS),
            "shape": [2, 1280, 4096], "device": GPU,
            "construction": "Set the common first hidden coordinate to 1 and adjacent coordinates j-1,j to "
                            "the BF16 half-ULP 2^-8. With a matrix of ones, the rounded dot product is "
                            "1+2^-7 if both halves reach the same accumulator before rounding. At an "
                            "intermediate round of a running partial, tie-to-even can discard them. "
                            "Check four far-separated output columns of each observed odd physical width "
                            "and verify the independently rounded reference as a positive control. "
                            "The experiment reads no language outcomes and performs no runtime timing."}
    if LOCK.exists():
        if json.loads(LOCK.read_text()) != plan:
            raise ValueError("The midpoint protocol changed")
    else:
        ROOT.mkdir(parents=True, exist_ok=True)
        save(LOCK, plan)
    return plan


def profile(hidden, weights, scratch):
    path = scratch / "odd_k_kernel_trace.json"
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                           torch.profiler.ProfilerActivity.CUDA]) as t:
        F.linear(hidden, weights)
        torch.cuda.synchronize(hidden.device)
    t.export_chrome_trace(str(path))
    raw = json.loads(path.read_text())["traceEvents"]
    return [{"name": e["name"], "args": e.get("args", {})} for e in raw
            if e.get("cat") in ("kernel", "gpu_memset")]


@torch.inference_mode()
def run(scratch):
    plan = freeze()
    scratch.mkdir(parents=True, exist_ok=True)
    path = ROOT / "boundary_probe.json"
    if path.exists():
        raise FileExistsError(path)
    lease = Path(f"/tmp/dry_disutil_20261218/cuda{GPU}.lease")
    with lease.open("r+") as fd:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        torch.cuda.set_device(GPU)
        device = f"cuda:{GPU}"
        torch.use_deterministic_algorithms(True)
        controls = {}
        for width in plan["widths"]:
            w = torch.ones((width, K), dtype=torch.bfloat16, device=device)
            columns = (0, width // 4, width // 2, width - 1)
            records, native_trace = {}, None
            for start in (2, 2 + M):
                j = torch.arange(start, min(start + M, K), device=device)
                row = torch.arange(len(j), device=device)
                x = torch.zeros((M, K), dtype=torch.bfloat16, device=device)
                x[:, 0] = 1
                x[row, j - 1] = 2. ** -8
                x[row, j] = 2. ** -8
                h = x.view(2, 1280, K)
                y = F.linear(h, w).view(M, width)[row][:, columns]
                if native_trace is None:
                    native_trace = profile(h, w, scratch)
                for at, flags in zip(j.tolist(), y.tolist(), strict=True):
                    if any(t != 1. + 2. ** -7 for t in flags):
                        records[at] = flags
            # Without intermediate BF16 precision, each selected coordinate
            # has the same representable answer, independently of splitting.
            ref_columns = F.linear(h.float(), w[columns[0]:columns[0]+1].float())[0, :4, 0]
            assert ref_columns.eq(1. + 2. ** -7).all()
            print(width, records, [x["args"].get("grid") for x in native_trace], flush=True)
            controls[width] = {"output_columns": columns, "different_from_one_rounding": records,
                               "captured_kernel_and_launch": native_trace}
        save(path, {"protocol_sha256": sha256(LOCK), "widths": controls,
                    "allow_bf16_reduced_precision": torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("freeze", "run"))
    cli.add_argument("--scratch", default=Path("/tmp/dry_disutil_20261218/olmo_odd_k_segments"), type=Path)
    args = cli.parse_args()
    freeze()
    print("boundary lock", sha256(LOCK), flush=True)
    if args.action == "run":
        run(args.scratch)
