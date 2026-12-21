"""Independently check selected saved RMS sketches with direct FP64 Gram subtraction."""

import argparse
import json
from pathlib import Path

import torch
from report_query_frontier import save
from safetensors import safe_open


def audit(args):
    plan = json.loads(args.plan.read_text())
    teacher = Path(plan["teacher"])
    files = json.loads((teacher / "model.safetensors.index.json").read_text())["weight_map"]
    paths = [Path(plan[key]) for key in ("base", "candidate")]
    configs = [json.loads((p / "config.json").read_text()) for p in paths]
    rows = []
    for label in args.projections:
        one_based, role = label.split(":", maxsplit=1)
        layer = int(one_based) - 1
        key = f"model.layers.{layer}.self_attn.{role}_proj.weight"
        layer_field = {"q": "compact_query", "k": "compact_key"}[role]
        with safe_open(teacher / files[key], framework="pt", device="cpu") as source:
            weight = source.get_tensor(key)
        trace = float(weight.double().square().sum())
        for path, config in zip(paths, configs, strict=True):
            saved = config[layer_field][layer]
            keep, rank = saved["keep"], saved["rank"]
            mask = torch.ones(weight.shape[0], dtype=torch.bool)
            mask[keep] = False
            removed = weight[mask].double()
            covariance = removed.T @ removed
            with safe_open(path / "model.safetensors", framework="pt", device="cpu") as compact:
                sketch = compact.get_tensor(key)[len(keep):].double()
            for r in sorted({rank, 16} if rank >= 16 else {rank}):
                vectors = sketch[:r-1]
                residual = covariance - vectors.T @ vectors
                raw = float(residual.norm()) / trace
                diag = sketch[-1].square() if r == rank else residual.diagonal().clamp_min(0)
                residual.diagonal().sub_(diag)
                rows.append({"layer": layer+1, "role": role, "checkpoint": path.name, "rank": r,
                             "configuration": "saved" if r == rank else "fixed_rank_prefix_counterfactual",
                             "raw_covariance_tail_over_trace": raw,
                             "with_diagonal_tail_over_trace": float(residual.norm()) / trace})
    save(args.output, rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=Path("reports/query_compact/olmo2_bounded_axes/plan.json"))
    parser.add_argument("--output", type=Path, default=Path("reports/query_compact/olmo2_bounded_axes/fp64_tail_audit.csv"))
    parser.add_argument("--projections", nargs="+", default=("1:k", "15:k", "4:q"))
    audit(parser.parse_args())
