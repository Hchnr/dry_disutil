"""Rank OLMo 2 FFN tails through a zero-text diagonal vocabulary pullback."""

import argparse
import gc
import json
import time
from hashlib import file_digest
from pathlib import Path

import torch
from olmo2_ffn_diagonal_propagation import (
    Marginals,
    attention_marginals,
    embedding_marginals,
    ffn_marginals,
    study,
    swiglu_marginals,
    teacher_model,
)
from olmo2_ffn_gaussian_fold import apply_layer
from olmo2_ffn_variable_budget import allocate_blocks, reference_selections
from query_layered_frontier import write_student
from report_query_frontier import relative, save

from drydistill.eval_data import sha256
from drydistill.eval_report import read_run
from drydistill.query_compact import read_weights
from drydistill.single_probe import dump
from drydistill.weight_moments import quadrature


def normalized(metric, identity_mass):
    return (1 - identity_mass) * metric / metric.mean().clamp_min(1e-20) + identity_mass


def rms_geometry(mean, variance, norm):
    energy = mean.square().sum() + variance.sum() + len(mean) * norm.variance_epsilon
    return Marginals(mean, variance).rms_gain(norm), mean / energy.clamp_min(1e-20)


def readout_metric(head, marginals, norm, chunk):
    """The centered vocabulary Gram diagonal through the local final RMS Jacobian."""
    mean, variance = marginals.mean, marginals.variance
    gain, radial = rms_geometry(mean, variance, norm)
    center = head.mean(0, dtype=torch.float32)
    result = torch.zeros_like(mean)
    for block in head.split(chunk):
        weighted = (block.float() - center) * gain
        projected = weighted - (weighted @ mean)[:, None] * radial
        result += projected.square().sum(0)
    return result


def pull_metric(tangent, metric, self_mass, neighbor_squares):
    """The diagonal of the self residual pullback plus identical neighboring paths."""
    weight = self_mass**2 + neighbor_squares
    diagonal_cross = metric * (1 + 2 * self_mass * tangent.diagonal())
    return (weight * (tangent.square().T @ metric) + diagonal_cross).clamp_min(0)


def attention_pull(layer, inputs, metric, self_mass, neighbors):
    attn = layer.self_attn
    operator = attn.o_proj.weight.float() @ attn.v_proj.weight.float()
    mean = operator @ inputs.mean
    neighbor_squares = (1 - self_mass)**2 / neighbors
    variance = (self_mass**2 + neighbor_squares) * (operator.square() @ inputs.variance)
    gain, radial = rms_geometry(mean, variance, layer.post_attention_layernorm)
    tangent = gain[:, None] * (operator - radial[:, None] * (mean @ operator))
    return pull_metric(tangent, metric, self_mass, neighbor_squares)


def ffn_pull(layer, inputs, metric, rule):
    gate, up, down = (p.weight.float() for p in (layer.mlp.gate_proj, layer.mlp.up_proj, layer.mlp.down_proj))
    moments = swiglu_marginals(gate, up, inputs, *rule)
    linear = moments.gate_gradient[:, None] * gate + moments.up_gradient[:, None] * up
    response = down @ linear
    innovation = ((moments.second - moments.mean.square()).clamp_min(0) - moments.explained_variance).clamp_min(0)
    down_square = down.square()
    mean = down @ moments.mean
    variance = response.square() @ inputs.variance + down_square @ innovation
    gain, radial = rms_geometry(mean, variance, layer.post_feedforward_layernorm)
    projection = mean @ down
    gain_square = gain.square()
    local = (down_square.T @ gain_square - 2 * projection * ((radial * gain_square) @ down)
             + projection.square() * (radial.square() @ gain_square))
    suffix_gain = gain_square * metric
    transport = (down_square.T @ suffix_gain - 2 * projection * ((radial * suffix_gain) @ down)
                 + projection.square() * (radial.square() @ suffix_gain))
    tangent = gain[:, None] * (response - radial[:, None] * (mean @ response))
    return moments.second * local.clamp_min(0), moments.second * transport.clamp_min(0), pull_metric(tangent, metric, 1., 0.)


def rankings(net, plan, full_anchor, old_uniform, device):
    rule = quadrature(device, order=plan["marginal_order"])
    residual = embedding_marginals(net.model.embed_tokens.weight, plan["embedding_chunk"])
    self_mass, neighbors = plan["attention_self_mass"], plan["attention_neighbors"]
    identity = plan["metric_identity_mass"]
    traces = []
    for layer in net.model.layers:
        mid = attention_marginals(residual, layer, self_mass, neighbors)
        traces.append((residual, mid))
        gate, up, down = (p.weight.float() for p in (layer.mlp.gate_proj, layer.mlp.up_proj, layer.mlp.down_proj))
        moments = swiglu_marginals(gate, up, mid, *rule)
        _, residual = ffn_marginals(mid, gate, up, down, moments, layer.post_feedforward_layernorm)
    seed = readout_metric(net.lm_head.weight, residual, net.model.norm, plan["readout_chunk"])
    metric = normalized(seed, identity)
    fixed = plan["anchor_removed_per_layer"]
    upper = plan["max_extra_per_layer"]
    ranks, profiles, diagnostics = [], [], []
    layers = net.model.layers
    for i in range(len(layers) - 1, -1, -1):
        layer = layers[i]
        before, inputs = traces[i]
        local, transported, pulled = ffn_pull(layer, inputs, metric, rule)
        dual = torch.maximum(local, transported)
        if not torch.isfinite(dual).all() or not torch.isfinite(pulled).all():
            raise FloatingPointError(f"Nonfinite dual score or Jacobian at layer {i + 1}")
        original = local.argsort(stable=True)[:plan["removed_per_layer"]].tolist()
        anchor = full_anchor[i]["removed"]
        if set(original[:fixed]) != set(anchor) or set(original) != set(old_uniform[i]["removed"]):
            raise ValueError(f"Local ranking did not reproduce both frozen anchors at layer {i + 1}")
        eligible = dual.clone()
        eligible[anchor] = torch.inf
        tail = eligible.argsort(stable=True)[:upper]
        ranks.append([*anchor, *tail.tolist()])
        profiles.append(dual[tail].double().tolist())
        q = torch.quantile(metric, torch.tensor([.05, .5, .95], device=device))
        diagnostics.append({"layer": i + 1, "metric_p05": float(q[0]), "metric_p50": float(q[1]),
                            "metric_p95": float(q[2]), "metric_max": float(metric.max()),
                            "original_tail_overlap": len(set(tail[:128].tolist()) & set(original[fixed:])),
                            "transport_dominant_candidates": int((transported[tail] > local[tail]).sum())})
        metric = normalized(pulled, identity)
        metric = normalized(attention_pull(layer, before, metric, self_mass, neighbors), identity)
    diagnostics.reverse()
    ranks.reverse()
    profiles.reverse()
    return ranks, profiles, diagnostics, {"head_min": float(seed.min()), "head_max": float(seed.max()),
                                          "head_mean": float(seed.mean())}


@torch.inference_mode()
def export(fixed, bounded, device):
    first, second = study(fixed), study(bounded)
    shared = first.keys() - {"mode", "candidate", "results", "selection"}
    if any(first[key] != second[key] for key in shared) or (first["mode"], second["mode"]) != ("fixed", "bounded"):
        raise ValueError("The candidates must share the frozen ranking and parameter target")
    previous, uniform = reference_selections(first)
    base = Path(first["base"])
    with (base / "model.safetensors").open("rb") as file:
        if file_digest(file, "sha256").hexdigest() != previous["base_model_sha256"]:
            raise ValueError("Changed physical Q/K checkpoint")
    paths = [Path(plan["candidate"]) for plan in (first, second)]
    if any(path.exists() for path in paths):
        raise ValueError("Use fresh candidate directories")
    net = teacher_model(first, device)
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    ranks, profiles, diagnostics, summary = rankings(net, first, previous["layers"], uniform["layers"], device)
    torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - started
    peak = torch.cuda.max_memory_allocated(device)
    del net
    gc.collect()
    torch.cuda.empty_cache()
    save(fixed.parent / "layer_metrics.csv", diagnostics)
    dump(fixed.parent / "ranking_profile.json", {**summary, "ranking_seconds": elapsed, "peak_allocated_bytes": peak})
    group, total = first["group_size"], first["total_extra"]
    lower, upper = first["min_extra_per_layer"], first["max_extra_per_layer"]
    width = first["width"] + first["removed_per_layer"]
    common = first["anchor_removed_per_layer"]
    baseline_count, remainder = divmod(total, len(ranks))
    if remainder or any(x % group for x in (lower, upper, total)):
        raise ValueError("Unaligned dual budget")
    increments = [[sum(row[start:start+group]) for start in range(lower, upper, group)] for row in profiles]
    added_blocks = allocate_blocks(increments, (total - lower * len(ranks)) // group)
    extra = [lower + group * count for count in added_blocks]
    if sum(extra) != total:
        raise ValueError("Wrong number of added removals")
    widths = [width - common - count for count in extra]
    save(bounded.parent / "allocation.csv", [
        {"layer": i + 1, "extra_removed": n, "width": w, "fixed_dual_tail": sum(cost[:baseline_count]),
         "bounded_dual_tail": sum(cost[:n])} for i, (n, w, cost) in enumerate(zip(extra, widths, profiles, strict=True))
    ])
    config = json.loads((base / "config.json").read_text())
    config["intermediate_size"] = first["width"]
    source = read_weights(base)
    for file, plan, target, counts in zip((fixed, bounded), (first, second), paths,
                                          ([baseline_count] * len(ranks), extra), strict=True):
        weights = dict(source)
        metadata = dict(config)
        if plan["mode"] == "bounded":
            metadata["intermediate_sizes"] = widths
        layers = []
        for i, (rank, count) in enumerate(zip(ranks, counts, strict=True)):
            removed = rank[:common + count]
            apply_layer(weights, i, {"removed": removed, "folds": []})
            layers.append({"layer": i + 1, "removed": removed, "width": width - len(removed)})
        params = sum(x.numel() for x in weights.values())
        if params != first["parameters"]:
            raise ValueError("Changed physical parameter count")
        digest = write_student(weights, metadata, base, target)
        dump(target / "mapping.json", {
            "mode": plan["mode"], "parameters": params, "original_parameters": plan["teacher_parameters"],
            "plan_sha256": sha256(file), "model_sha256": digest,
            "base_model_sha256": previous["base_model_sha256"], "calibration_tokens": 0,
            "forward_passes": 0, "backward_steps": 0, "layers": layers,
            "reference_mapping_sha256": plan["reference_mapping_sha256"],
            "uniform_mapping_sha256": plan["uniform_mapping_sha256"],
        })
        print(f"{target.name}: {params} parameters, sha256={digest}", flush=True)


def compare(fixed, bounded):
    plans = [study(fixed), study(bounded)]
    uniform = json.loads(Path(plans[0]["uniform_study"]).read_text())
    columns = {p["mode"]: p for p in plans}
    columns["unary"] = uniform
    result = []
    for task in plans[0]["development"]:
        observations, expected = {}, None
        for name, plan in columns.items():
            path = Path(plan["results"]) / task / Path(plan["candidate"]).name
            meta, rows = read_run(path)
            protocol = {k: v for k, v in meta["protocol"].items() if k != "variable_width_adapter"}
            settings = protocol, meta["data"], meta["tokenizer_sha256"], meta["parameters"]
            if expected is not None and settings != expected:
                raise ValueError(f"Unmatched scoring setup: {path}")
            expected = settings
            observations[name] = rows[task]
        for a, b in (("fixed", "unary"), ("bounded", "unary"), ("bounded", "fixed")):
            left, right = (observations[key] for key in (a, b))
            if [(r["id"], r["tokens"]) for r in left] != [(r["id"], r["tokens"]) for r in right]:
                raise ValueError("Unmatched paired documents")
            ppl, delta, low, high = relative(left, right)
            result.append({"task": task, "model": a, "reference": b, "ppl": ppl,
                           "change_percent": delta, "lower": low, "upper": high})
    save(fixed.parent / "paired_transport.csv", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixed", type=Path, required=True)
    parser.add_argument("--bounded", type=Path, required=True)
    parser.add_argument("--device", default="cuda:6")
    parser.add_argument("step", choices=("export", "compare"))
    args = parser.parse_args()
    if args.step == "export":
        export(args.fixed, args.bounded, args.device)
    else:
        compare(args.fixed, args.bounded)
