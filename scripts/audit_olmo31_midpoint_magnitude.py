"""Compare row-relative weight magnitude with observed BF16 teacher divergence."""

import argparse
from contextlib import ExitStack
from pathlib import Path

import torch

from drydistill.bf16_midpoint_rounding import midpoint_ties
from scripts import audit_olmo31_joint_teacher_storage as storage
from scripts import olmo31_ffn_tie_rounding as experiment
from scripts.ifeval_run import sha, write_json
from scripts.olmo3_think_row_transport import Checkpoint

PATH = experiment.REPORT / "magnitude_by_module.json"
THINK = storage.REPORT.parent / "olmo3_think_complementarity" / "prefix_posterior_transfer" / "protocol.json"


def selection_summary(mask, a, b, distances, loss, tied):
    return {"entries": int(mask.sum()), "equal": int((a.eq(b) & mask).sum()),
            "teacher_gap_sse": float((distances * mask).sum(dtype=torch.float64)),
            "midpoint_rounding_sse": float((loss * mask).sum(dtype=torch.float64)),
            "ties": int((tied & mask).sum())}


def measure(a, b, device):
    parts = {group: [] for group in ("lower_half", "middle", "upper_decile", "all")}
    for left, right in zip(a.split(256), b.split(256), strict=True):
        left, right = left.to(device), right.to(device)
        reference = (left.float() + right.float()) * .5
        base = reference.to(torch.bfloat16)
        midpoint, steps = midpoint_ties(left, right, base)
        magnitude = midpoint.abs()
        lo, hi = (magnitude.kthvalue(k, dim=1).values[:, None] for k in
                  (a.shape[1] // 2, a.shape[1] - a.shape[1] // 10))
        small, large = magnitude <= lo, magnitude > hi
        groups = {"lower_half": small, "middle": (~small & ~large),
                  "upper_decile": large, "all": torch.ones_like(large)}
        distances = (left.float() - right.float()).square()
        loss = (base.float() - midpoint).square()
        l, r, ties = left.view(torch.int16), right.view(torch.int16), steps != 0
        for label, mask in groups.items():
            parts[label].append(selection_summary(mask, l, r, distances, loss, ties))
    return {label: {metric: sum(row[metric] for row in values) for metric in values[0]}
            for label, values in parts.items()}


def run(device):
    original = experiment.freeze()
    roles = experiment.READ(THINK)["sources"]
    pairs = {"code31_math31": [original["models"][r] for r in ("code", "math31")],
             "math_anchor_think": [roles[r] for r in ("anchor", "think")]}
    results = {}
    for pair, sources in pairs.items():
        with ExitStack() as stack:
            checkpoints = [Checkpoint(stack, spec) for spec in sources]
            table = []
            for layer in storage.LAYERS:
                for group, projections in storage.PROJECTIONS.items():
                    for kind in projections:
                        name = f"model.layers.{layer}.{group}.{kind}.weight"
                        a, b = (source.tensor(name) for source in checkpoints)
                        if a.shape != b.shape or a.ndim != 2:
                            raise ValueError(f"Shape mismatch for {name}")
                        slices = measure(a, b, device)
                        table.append({"layer": layer, "projection": kind, "slice": slices})
                print(pair, layer, flush=True)
            results[pair] = table
    write_json(PATH, {"pins": {str(p): sha(p) for p in (Path(__file__), experiment.LOCK, THINK)},
                      "sources": pairs, "results": results,
                      "scope": "Across five equally spaced layers, analyze every coefficient of seven dense "
                               "projections for each same-topology BF16 pair. Rank each row by magnitude of the "
                               "FP32 midpoint. All cutoff ties stay in the lower bin. No activations are used."})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    run(torch.device(parser.parse_args().device))
