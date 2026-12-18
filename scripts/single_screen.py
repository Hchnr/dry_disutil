"""Time lower-bound screening on frozen M1 candidates, independent of activation data.

This diagnostic never changes a checkpoint. Timings include weight projection,
screening and search. Warm-up runs are omitted, and loading is timed separately.
"""

import argparse
from pathlib import Path
import json
import time

import numpy as np
import torch

from drydistill.single import score_edges
from drydistill.single_probe import dump, load, projections


def measured(fn, repeats, device):
    samples = []
    for _ in range(repeats + 1):
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t = time.perf_counter()
        value = fn()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        samples.append(time.perf_counter() - t)
    return value, {"seconds": samples[1:], "median_s": float(np.median(samples[1:]))}


def screened_best(weights, src, dst, order, guard):
    """Execute two actual batches of pair integration.

    First evaluate the candidate with the smallest lower bound per row, then
    integrate only candidates whose bounds could beat the first-pass winner.
    This allows vectorization at the cost of skipping fewer candidates than a
    fully sequential branch-and-bound implementation.
    """
    g, u, d, gain = weights
    lower = score_edges(g, u, d, src, dst, gain, even=True).error
    rows = torch.arange(len(src), device=src.device)
    best = lower.argmin(1)
    first = score_edges(g, u, d, src[rows, best], dst[rows, best], gain, order=order).error
    active = lower <= first[:, None] * (1 + guard) + 1e-18
    active[rows, best] = False
    cost = torch.full_like(lower, torch.inf)
    cost[rows, best] = first
    a, b = torch.where(active)
    if len(a):
        cost[a, b] = score_edges(g, u, d, src[a, b], dst[a, b], gain, order=order).error
    return cost.min(1), len(rows) + len(a)


@torch.inference_mode()
def run(args):
    cfg = json.loads(args.config.read_text())
    name = args.model
    root = args.results / name
    device = torch.device(args.device)
    start = time.perf_counter()
    model, _ = load(name, cfg, device)
    report = {"load_seconds": time.perf_counter() - start, "layers": {}}
    meta = cfg["models"][name]
    for layer in meta["diagnostic_layers"]:
        weights = projections(model.model.layers[layer - 1], meta["pre_norm"])
        data = np.load(root / f"predictions-{layer}.npz")
        src = torch.as_tensor(data["src"], device=device)
        dst = torch.as_tensor(data["dst"], device=device)
        g, u, d, gain = weights

        def full():
            return score_edges(g, u, d, src, dst, gain, order=cfg["order"]).error.min(1)

        def screen():
            return screened_best(weights, src, dst, cfg["order"], cfg["even_guard"])

        dense, t1 = measured(full, args.repeats, device)
        (picked, count), t2 = measured(screen, args.repeats, device)
        np.testing.assert_array_equal(dense.indices.cpu().numpy(), data["weight"])
        audit_src = src[:8, 0]
        full_dst = torch.arange(len(g), device=device)[None, :].expand(len(audit_src), -1)
        full_dst = full_dst[full_dst != audit_src[:, None]].view(len(audit_src), -1)

        def exhaustive():
            return score_edges(
                g, u, d, audit_src[:, None].expand_as(full_dst), full_dst, gain, order=cfg["order"]
            ).error.min(1)

        exhaustive_result, t3 = measured(exhaustive, args.repeats, device)
        errors = dense.values[: len(audit_src)]
        report["layers"][layer] = {
            "unscreened": t1,
            "screened": t2,
            "exhaustive_audit": t3,
            "candidates": src.numel(),
            "actually_integrated": count,
            "skipped": src.numel() - count,
            "screen_wrong_index": int((dense.indices != picked.indices).sum()),
            "screen_wrong_error": int(
                (picked.values > dense.values * (1 + cfg["even_guard"]) + 1e-18).sum()
            ),
            "audit_rows": len(audit_src),
            "all_candidates": full_dst.numel(),
            "candidate_misses": int(
                (errors > exhaustive_result.values * (1 + cfg["even_guard"]) + 1e-18).sum()
            ),
        }
    dump(root / "screen.json", report)
    for key in ("unscreened", "screened", "exhaustive_audit"):
        print(key, round(sum(x[key]["median_s"] for x in report["layers"].values()) * 1e3, 3), "ms")
    for key in (
        "candidates",
        "skipped",
        "screen_wrong_index",
        "screen_wrong_error",
        "candidate_misses",
        "audit_rows",
    ):
        print(key, sum(x[key] for x in report["layers"].values()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/single.json"))
    parser.add_argument("--results", type=Path, default=Path("results/s"))
    parser.add_argument("--model", default="qwen")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--repeats", type=int, default=7)
    run(parser.parse_args())
