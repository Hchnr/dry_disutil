"""Measure the actual BF16 matched-control operator error on frozen teachers."""

import math
from contextlib import ExitStack
from pathlib import Path

import torch

from scripts.ifeval_run import sha, write_json
from scripts.olmo3_coupled_ov_fusion import Checkpoint, operator_residual, pack, read
from scripts.olmo3_guarded_coupled_ov_export import REPORT


def audit():
    prior = REPORT.parent / "construction_protocol.json"
    control = REPORT / "matched.json"
    settings = read(prior)
    layout = settings["attention_axes"]
    roles = {r: settings["sources"][r] for r in ("anchor", "think")} | {"matched": read(control)["model"]}
    alpha = settings["alpha"]
    heads, kv, hidden = layout["num_attention_heads"], layout["num_key_value_heads"], layout["hidden_size"]
    dim, fanout = layout["head_dim"] or hidden // heads, heads // kv
    outcomes = []
    with ExitStack() as stack:
        checkpoints = {name: Checkpoint(stack, role) for name, role in roles.items()}
        for layer in range(layout["num_hidden_layers"]):
            prefix = f"model.layers.{layer}.self_attn"
            keys = (f"{prefix}.o_proj.weight", f"{prefix}.v_proj.weight")
            matrices = {r: pack(*(model.tensor(k) for k in keys), kv, fanout, dim)
                        for r, model in checkpoints.items()}
            groups = []
            for start in range(0, kv, 4):
                region = slice(start, start + 4)
                (ao, av), (to, tv), (o, v) = (tuple(x[region].float() for x in matrices[r])
                                               for r in ("anchor", "think", "matched"))
                left = torch.cat((ao * math.sqrt(1 - alpha), to * math.sqrt(alpha)), dim=-1)
                right = torch.cat((av * math.sqrt(1 - alpha), tv * math.sqrt(alpha)), dim=-2)
                groups.extend(operator_residual(left, right, o, v).tolist())
            outcomes.append({"layer": layer, "group_residual": groups})
            print(layer, sum(groups), flush=True)
    total = sum(sum(l["group_residual"]) for l in outcomes)
    stats = REPORT.parent / "operator_statistics.json"
    report = {"pins": {str(p): sha(p) for p in (Path(__file__), prior, control, stats)}, "per_layer": outcomes,
              "matched_squared_residual": total,
              "relative_reduction_vs_plain": 1 - total / read(stats)["totals"]["plain_residual"]}
    write_json(REPORT / "matched_operator_audit.json", report)


if __name__ == "__main__":
    with torch.inference_mode():
        audit()
