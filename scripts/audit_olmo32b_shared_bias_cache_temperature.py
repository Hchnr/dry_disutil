"""Measure the effect of reserved V stride and cold operands on exact attention."""

import argparse
import fcntl
from pathlib import Path
from statistics import median

import bench_olmo32b_shared_sliding_bias as experiment
import torch
from olmo32b_shared_sliding_bias import efficient_masked_sdpa, prepare_bias


@torch.inference_mode()
def run(device, output):
    torch.cuda.set_device(device)
    torch.use_deterministic_algorithms(True)
    rng = torch.Generator(device=device).manual_seed(95083)
    fixture = {"batch": 1, "kv_groups": 8, "q_heads": 40, "length": 4096, "width": 128,
               "added_reserve": 22, "window_start": 7, "flush_bytes": 96 * 1024 * 1024}

    def bf16(shape):
        return torch.randn(shape, dtype=torch.bfloat16, device=device, generator=rng)

    q = bf16((1, 40, 1, 128))
    k = bf16((1, 8, 4096, 128))
    v = bf16((1, 8, 4118, 128))[:, :, 7:4103]
    dense = v.contiguous()
    materialized = v.contiguous()
    flush_source = torch.empty((fixture["flush_bytes"],), dtype=torch.uint8, device=device).fill_(37)
    flush_target = torch.empty_like(flush_source)
    bias = prepare_bias(torch.ones((1, 1, 1, 4096), dtype=torch.bool, device=device), 8)

    def attention(value):
        return efficient_masked_sdpa(q, k, value, bias, scale=128**-0.5)

    if not experiment.signed.exact(attention(dense), attention(v)):
        raise ValueError("The reserved V stride changed exact attention")
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    arms = ("warm_dense", "cold_dense", "warm_reserved", "cold_reserved", "cold_reserved_with_timed_copy")
    rounds = []
    for i in range(10):
        rotated = arms[i % len(arms):] + arms[:i % len(arms)]
        order = rotated if i < len(arms) else tuple(reversed(rotated))
        measured = {}
        for arm in order:
            value = dense if arm.endswith("dense") else v
            runs = []
            for _ in range(19):
                attention(value)
                if arm.startswith("cold"):
                    flush_target.copy_(flush_source)
                begin.record()
                if arm.endswith("copy"):
                    materialized.copy_(value)
                    attention(materialized)
                else:
                    attention(value)
                end.record()
                end.synchronize()
                runs.append(1000 * begin.elapsed_time(end))
            measured[arm] = runs
        rounds.append({"order": order, "gpu_us": measured})
    results = {arm: float(median(median(row["gpu_us"][arm]) for row in rounds)) for arm in arms}
    files = (Path(__file__), Path("scripts/olmo32b_shared_sliding_bias.py"))
    experiment.shared.save(output, {"device": str(device), "inputs": fixture, "exact_bf16": True,
                                   "whole_operands_cold": True, "extra_copy_is_timed": True,
                                   "median_gpu_us": results, "rounds": rounds,
                                   "source_sha256": {str(p): experiment.shared.sha256(p) for p in files}})
    print(results, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, default=6)
    parser.add_argument("--output", type=Path, default=experiment.OUT / "cache_temperature.json")
    args = parser.parse_args()
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with (experiment.base.ROOT.parent / f"cuda{args.gpu}.lease").open("r+") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(torch.device(f"cuda:{args.gpu}"), args.output)
