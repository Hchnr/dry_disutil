"""Allocate a fixed OLMo 2 FFN tail budget across physically variable widths."""

import argparse
import gc
import heapq
import json
import math
import time
from hashlib import file_digest
from pathlib import Path

import torch
from olmo2_ffn_diagonal_propagation import (
    attention_marginals,
    embedding_marginals,
    ffn_marginals,
    study,
    swiglu_marginals,
    teacher_model,
)
from olmo2_ffn_gaussian_fold import apply_layer
from query_layered_frontier import write_student
from report_query_frontier import save

from drydistill.eval_data import sha256
from drydistill.query_compact import read_weights
from drydistill.single_probe import dump
from drydistill.weight_moments import quadrature


def allocate_blocks(costs, block_budget):
    """Select the least expensive available prefix blocks from convex layer costs."""
    if (not costs or block_budget < 0 or block_budget > sum(map(len, costs))
        or any(not row or any(not math.isfinite(x) or x < 0 for x in row)
               or any(a > b for a, b in zip(row, row[1:])) for row in costs)):
        raise ValueError("Expected finite nonnegative nondecreasing block costs and a feasible budget")
    heap = [(row[0], layer, 0) for layer, row in enumerate(costs)]
    heapq.heapify(heap)
    counts = [0] * len(costs)
    for _ in range(block_budget):
        _, layer, block = heapq.heappop(heap)
        following = block + 1
        counts[layer] = following
        if following < len(costs[layer]):
            heapq.heappush(heap, (costs[layer][following], layer, following))
    return counts


def reference_selections(plan):
    anchor_study = json.loads(Path(plan["reference_study"]).read_text())
    uniform_plan = Path(plan["uniform_study"])
    if sha256(uniform_plan) != plan["uniform_study_sha256"]:
        raise ValueError("Changed same-budget comparison plan")
    uniform = json.loads(uniform_plan.read_text())
    paths = [Path(item["candidate"]) / "mapping.json" for item in (anchor_study, uniform)]
    for path, digest in zip(paths, (plan["reference_mapping_sha256"], plan["uniform_mapping_sha256"]), strict=True):
        if sha256(path) != digest:
            raise ValueError(f"Changed frozen channel selections: {path}")
    return [json.loads(path.read_text()) for path in paths]


def channel_costs(model, plan, references, device):
    anchor, uniform = (item["layers"] for item in references)
    group, cap = plan["group_size"], plan["max_extra_per_layer"]
    fixed, uniform_count = plan["anchor_removed_per_layer"], plan["removed_per_layer"]
    nodes = quadrature(device, order=plan["marginal_order"])
    residual = embedding_marginals(model.model.embed_tokens.weight, plan["embedding_chunk"])
    orders, costs, totals = [], [], []
    for i, layer in enumerate(model.model.layers):
        inputs = attention_marginals(residual, layer, plan["attention_self_mass"], plan["attention_neighbors"])
        gate, up, down = (proj.weight.float() for proj in (layer.mlp.gate_proj, layer.mlp.up_proj, layer.mlp.down_proj))
        moments = swiglu_marginals(gate, up, inputs, *nodes)
        metric, residual = ffn_marginals(inputs, gate, up, down, moments, layer.post_feedforward_layernorm)
        score = (moments.second * metric).clamp_min(0)
        order = score.argsort(stable=True)[:fixed + cap]
        ids = order.tolist()
        if set(ids[:fixed]) != set(anchor[i]["removed"]) or set(ids[:uniform_count]) != set(uniform[i]["removed"]):
            raise ValueError(f"Frozen local channel order failed to reproduce layer {i + 1}")
        total = score.double().sum()
        blocks = score[order[fixed:]].double().reshape(-1, group).sum(1) / total
        orders.append(ids)
        costs.append(blocks.tolist())
        totals.append(float(total))
    return orders, costs, totals


@torch.inference_mode()
def export(path, device):
    plan = study(path)
    references = reference_selections(plan)
    base, candidate = (Path(plan[key]) for key in ("base", "candidate"))
    if candidate.exists():
        raise ValueError(f"Use a fresh candidate directory: {candidate}")
    fixed, group, cap, total = (plan[key] for key in ("anchor_removed_per_layer", "group_size",
                                                    "max_extra_per_layer", "total_extra"))
    original_width = plan["width"] + plan["removed_per_layer"]
    if total % group or cap % group or fixed + cap >= original_width:
        raise ValueError("Invalid aligned FFN budget")
    with (base / "model.safetensors").open("rb") as weights:
        if file_digest(weights, "sha256").hexdigest() != references[0]["base_model_sha256"]:
            raise ValueError("Changed fixed Q/K base")
    model = teacher_model(plan, device)
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()
    orders, costs, totals = channel_costs(model, plan, references, device)
    torch.cuda.synchronize(device)
    ranking_seconds = time.perf_counter() - start
    peak = torch.cuda.max_memory_allocated(device)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    assigned = allocate_blocks(costs, total // group)
    widths = [original_width - fixed - count * group for count in assigned]
    if sum(assigned) * group != total or len(set(widths)) < 2 or sum(widths) != len(widths) * plan["width"]:
        raise ValueError("The physical widths must be variable and use the exact frozen budget")
    layers = []
    for i, (order, row, count, width, energy) in enumerate(zip(orders, costs, assigned, widths, totals, strict=True)):
        record = {"layer": i + 1, "width": width, "extra_removed": count * group,
                  "all_channel_score": energy, "normalized_tail_risk": sum(row[:count]),
                  "uniform_normalized_tail_risk": sum(row[:(plan["removed_per_layer"] - fixed) // group])}
        layers.append({**record, "removed": order[:fixed + count * group]})
        print(record, flush=True)
    save(path.parent / "allocation.csv", [{key: v for key, v in row.items() if key != "removed"} for row in layers])
    save(path.parent / "marginal_blocks.csv", [
        {"layer": i + 1, "extra_removed": (j + 1) * group, "normalized_marginal_risk": cost,
         "selected": j < assigned[i]} for i, row in enumerate(costs) for j, cost in enumerate(row)
    ])
    config = json.loads((base / "config.json").read_text())
    config.update(intermediate_size=plan["width"], intermediate_sizes=widths)
    weights = read_weights(base)
    for i, layer in enumerate(layers):
        apply_layer(weights, i, {"removed": layer["removed"], "folds": []})
    parameters = sum(value.numel() for value in weights.values())
    if parameters != plan["parameters"]:
        raise ValueError("Unexpected physical variable-width parameter count")
    digest = write_student(weights, config, base, candidate)
    dump(candidate / "mapping.json", {
        "mode": "bounded_axes_ffn_variable_budget", "parameters": parameters,
        "original_parameters": plan["teacher_parameters"], "model_sha256": digest,
        "base_model_sha256": references[0]["base_model_sha256"], "plan_sha256": sha256(path),
        "reference_mapping_sha256": plan["reference_mapping_sha256"],
        "uniform_mapping_sha256": plan["uniform_mapping_sha256"], "calibration_tokens": 0,
        "forward_passes": 0, "backward_steps": 0, "ranking_seconds": ranking_seconds,
        "peak_allocated_bytes": peak, "layers": layers,
    })
    print(f"{candidate.name}: {parameters} parameters, width={min(widths)}–{max(widths)}, sha256={digest}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--device", default="cuda:6")
    args = parser.parse_args()
    export(args.plan, args.device)
