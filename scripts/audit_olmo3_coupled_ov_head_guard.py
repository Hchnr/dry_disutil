"""Measure a per-head same-dose limit without decoding or writing a new checkpoint."""

import math
from contextlib import ExitStack
from pathlib import Path

import torch

from scripts.ifeval_run import sha, write_json
from scripts.olmo3_coupled_ov_fusion import REPORT, Checkpoint, operator_residual, pack, read

STEPS = 16


def squared_distance(output, value, ref_o, ref_v):
    return (output.float() - ref_o).square().sum(dim=(-1, -2), dtype=torch.float64) + (
        value.float() - ref_v).square().sum(dim=(-1, -2), dtype=torch.float64)


def guard(product, plain, radius):
    po, pv = plain
    go, gv = product
    smaller = torch.zeros_like(radius, dtype=torch.float32)
    larger = torch.ones_like(smaller)
    for _ in range(STEPS):
        trial = (smaller + larger) / 2
        factor = trial[..., None, None]
        out = torch.lerp(po, go, factor).bfloat16()
        value = torch.lerp(pv, gv, factor).bfloat16()
        allowed = squared_distance(out, value, po, pv) <= radius
        smaller = torch.where(allowed, trial, smaller)
        larger = torch.where(allowed, larger, trial)
    factor = smaller[..., None, None]
    return smaller, torch.lerp(po, go, factor).bfloat16(), torch.lerp(pv, gv, factor).bfloat16()


def audit():
    protocol_file = REPORT / "construction_protocol.json"
    stats_file = REPORT / "operator_statistics.json"
    receipt_files = {r: REPORT / f"{r}.json" for r in ("product", "gauge")}
    prior = read(protocol_file)
    prior_stats = read(stats_file)
    inputs = prior["sources"] | {key: read(path)["model"] for key, path in receipt_files.items()}
    axes = prior["attention_axes"]
    heads, kv, hidden = axes["num_attention_heads"], axes["num_key_value_heads"], axes["hidden_size"]
    dim, fanout = axes["head_dim"] or hidden // heads, heads // kv
    alpha = prior["alpha"]
    summary = {
        "pins": {str(p): sha(p) for p in (Path(__file__), protocol_file, stats_file, *receipt_files.values())},
        "rule": "Clip the physical product update to each gauge-control head's stored squared dose. Use the "
                "last allowed coefficient after 16 bisection steps along a linear factor-space path from the "
                "unchanged interpolation checkpoint. Head groups already within dose keep the product weights.",
        "scope": "Weight-only audit motivated by results on the historical attention panel. No new model files "
                 "or generations. Any subsequent generative test needs an unused panel.",
    }
    write_json(REPORT / "head_guard_protocol.json", summary)
    guards = []
    with ExitStack() as stack:
        sources = {role: Checkpoint(stack, spec) for role, spec in inputs.items()}
        for layer in prior_stats["layers"]:
            number, group = layer["layer"], layer["groups"]
            index = [i for i, (product, gauge) in enumerate(zip(group["product_weight_distance"],
                     group["gauge_weight_distance"], strict=True)) if product > gauge]
            if not index:
                continue
            name = f"model.layers.{number}.self_attn"
            factors = {}
            for role, source in sources.items():
                output = source.tensor(f"{name}.o_proj.weight")
                value = source.tensor(f"{name}.v_proj.weight")
                factors[role] = tuple(x[index].float() for x in pack(output, value, kv, fanout, dim))
            po, pv = factors["plain"]
            radii = squared_distance(*factors["gauge"], po, pv)
            before = squared_distance(*factors["product"], po, pv)
            dose, output, value = guard(factors["product"], factors["plain"], radii)
            after = squared_distance(output, value, po, pv)
            if not (after <= radii).all():
                raise ValueError(f"Head cap failed at layer {number}")
            ao, av = factors["anchor"]
            to, tv = factors["think"]
            left = torch.cat((ao * math.sqrt(1 - alpha), to * math.sqrt(alpha)), dim=-1)
            right = torch.cat((av * math.sqrt(1 - alpha), tv * math.sqrt(alpha)), dim=-2)
            residual = operator_residual(left, right, output.float(), value.float())
            for i, selected in enumerate(index):
                guards.append({"layer": number, "group": selected, "coefficient": dose[i].item(),
                               "before_dose": before[i].item(), "after_dose": after[i].item(),
                               "gauge_dose": radii[i].item(), "residual": residual[i].item(),
                               "old_residual": group["product_residual"][selected]})
    totals = prior_stats["totals"]
    residual = totals["product_residual"] + sum(g["residual"] - g["old_residual"] for g in guards)
    square_dose = totals["product_weight_distance"] + sum(g["after_dose"] - g["before_dose"] for g in guards)
    report = {"protocol_sha256": sha(REPORT / "head_guard_protocol.json"), "clipped_groups": guards,
              "total_residual": residual, "total_squared_dose": square_dose,
              "reduction_vs_plain": 1 - residual / totals["plain_residual"]}
    write_json(REPORT / "head_guard_weight_audit.json", report)
    print("clipped groups", len(guards), "residual", residual, "squared dose", square_dose)


if __name__ == "__main__":
    with torch.inference_mode():
        audit()
