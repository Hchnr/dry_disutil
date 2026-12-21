"""Extend the frozen OLMo 2 FFN cut using a local joint risk in a bounded pool."""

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
    study,
    swiglu_marginals,
    teacher_model,
)
from olmo2_ffn_gaussian_fold import apply_layer
from query_layered_frontier import write_student
from report_query_frontier import relative, save

from drydistill.eval_data import sha256
from drydistill.eval_report import read_run
from drydistill.query_compact import read_weights
from drydistill.single_probe import dump
from drydistill.weight_moments import quadrature


def greedy_append(kernel, anchor, count):
    """Minimize the exact marginal of the supplied quadratic at each addition."""
    costs = kernel.diagonal()[anchor:] + 2 * kernel[:anchor, anchor:].sum(0)
    appended = []
    for _ in range(count):
        index = costs.argmin().reshape(1)
        appended.append(index + anchor)
        costs = costs + 2 * kernel.index_select(0, index + anchor).flatten()[anchor:]
        costs.scatter_(0, index, torch.inf)
    return torch.cat(appended)


def ffn_branch(inputs, gate, up, down, moments, norm):
    linear = moments.gate_gradient[:, None] * gate + moments.up_gradient[:, None] * up
    innovation = ((moments.second - moments.mean.square()).clamp_min(0) - moments.explained_variance).clamp_min(0)
    down_square = down.square()
    response = down @ linear
    output_mean = down @ moments.mean
    output_var = response.square() @ inputs.variance + down_square @ innovation
    gain = Marginals(output_mean, output_var).rms_gain(norm)
    gain_square = gain.square()
    energy = output_mean.square().sum() + output_var.sum() + len(output_mean) * norm.variance_epsilon
    radial = output_mean / energy.clamp_min(1e-20)
    projection = output_mean @ down
    metric = (down_square.T @ gain_square - 2 * projection * ((radial * gain_square) @ down)
              + projection.square() * (radial.square() @ gain_square))
    residual_var = inputs.variance + output_var * gain_square + 2 * response.diagonal() * inputs.variance * gain
    residual = Marginals(inputs.mean + output_mean * gain, residual_var.clamp_min(0))
    return residual, metric.clamp_min(0), linear, innovation, gain, radial, projection


def correlation(gram):
    norm = gram.diagonal().clamp_min(1e-20).rsqrt()
    return gram * norm[:, None] * norm[None, :]


def pair_kernel(inputs, moments, down, pool, score, linear, innovation, gain, radial, projection):
    weighted = linear[pool] * inputs.variance.sqrt()
    mean = moments.mean[pool]
    activations = weighted @ weighted.T + mean[:, None] * mean[None, :]
    activations.diagonal().add_(innovation[pool])
    columns = gain[:, None] * (down[:, pool] - radial[:, None] * projection[pool])
    directions = columns.T @ columns
    scale = score[pool].sqrt()
    kernel = correlation(activations) * correlation(directions) * scale[:, None] * scale[None, :]
    kernel.diagonal().copy_(score[pool])
    return kernel


def masked_cost(kernel, ids):
    return float(kernel.index_select(0, ids).index_select(1, ids).sum())


def derive(model, plan, previous, device):
    rules = quadrature(device, order=plan["marginal_order"])
    residual = embedding_marginals(model.model.embed_tokens.weight, plan["embedding_chunk"])
    anchor = plan["anchor_removed_per_layer"]
    added = plan["removed_per_layer"] - anchor
    chosen, unary, statistics = [], [], []
    for i, layer in enumerate(model.model.layers):
        inputs = attention_marginals(residual, layer, plan["attention_self_mass"], plan["attention_neighbors"])
        gate, up, down = (p.weight.float() for p in (layer.mlp.gate_proj, layer.mlp.up_proj, layer.mlp.down_proj))
        moments = swiglu_marginals(gate, up, inputs, *rules)
        residual, metric, linear, innovation, gain, radial, projection = ffn_branch(
            inputs, gate, up, down, moments, layer.post_feedforward_layernorm
        )
        score = (moments.second * metric).clamp_min(0)
        pool = score.argsort(stable=True)[:anchor + plan["additional_pool_size"]]
        if set(pool[:anchor].tolist()) != set(previous[i]["removed"]):
            raise ValueError(f"Did not reproduce the earlier diagonal cut at layer {i + 1}")
        kernel = pair_kernel(inputs, moments, down, pool, score, linear, innovation, gain, radial, projection)
        weight = plan["cross_scale"]
        shrunk = weight * kernel + torch.diag((1 - weight) * kernel.diagonal())
        if not torch.isfinite(shrunk).all():
            raise FloatingPointError(f"Nonfinite joint risk at layer {i + 1}")
        fixed = torch.arange(anchor, device=device)
        unary_ids = torch.arange(anchor + added, device=device)
        final_ids = torch.cat((fixed, greedy_append(shrunk, anchor, added)))
        joints, singles = pool[final_ids].tolist(), pool[unary_ids].tolist()
        chosen.append(joints)
        unary.append(singles)
        statistics.append({
            "layer": i + 1, "common_removed": len(set(joints) & set(singles)), "removed": len(joints),
            "all_channel_individual_cost": float(score.sum()),
            "unary_individual_cost": float(kernel.diagonal()[unary_ids].sum()),
            "joint_individual_cost": float(kernel.diagonal()[final_ids].sum()),
            "anchor_proxy": masked_cost(shrunk, fixed),
            "unary_proxy": masked_cost(shrunk, unary_ids), "joint_proxy": masked_cost(shrunk, final_ids),
            "unary_unshrunk_proxy": masked_cost(kernel, unary_ids), "joint_unshrunk_proxy": masked_cost(kernel, final_ids),
        })
        print(f"layer={i + 1:02} common={statistics[-1]['common_removed']} "
              f"proxy_ratio={statistics[-1]['joint_proxy'] / statistics[-1]['unary_proxy']:.6f}", flush=True)
    return chosen, unary, statistics


@torch.inference_mode()
def export(main, control, device):
    plan, null = study(main), study(control)
    shared = set(plan) - {"candidate", "results", "mode", "selection"}
    if any(plan[key] != null[key] for key in shared) or (plan["mode"], null["mode"]) != ("joint", "unary"):
        raise ValueError("Unmatched fixed-budget control plan")
    previous_plan = json.loads(Path(plan["reference_study"]).read_text())
    prior = Path(previous_plan["candidate"]) / "mapping.json"
    if sha256(prior) != plan["reference_mapping_sha256"]:
        raise ValueError("Changed frozen 256-channel anchor")
    previous = json.loads(prior.read_text())
    base = Path(plan["base"])
    targets = [Path(case["candidate"]) for case in (plan, null)]
    if any(path.exists() for path in targets):
        raise ValueError("Use fresh candidate directories")
    start = time.perf_counter()
    with (base / "model.safetensors").open("rb") as weights:
        if file_digest(weights, "sha256").hexdigest() != previous["base_model_sha256"]:
            raise ValueError("Changed physical source")
    network = teacher_model(plan, device)
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    rank_start = time.perf_counter()
    joint, unary, diagnostics = derive(network, plan, previous["layers"], device)
    torch.cuda.synchronize(device)
    ranking_seconds = time.perf_counter() - rank_start
    memory = torch.cuda.max_memory_allocated(device)
    del network
    gc.collect()
    torch.cuda.empty_cache()
    save(main.parent / "layer_risk.csv", diagnostics)
    source = read_weights(base)
    config = json.loads((base / "config.json").read_text())
    config["intermediate_size"] = plan["width"]
    for path, case, output, masks in zip((main, control), (plan, null), targets, (joint, unary), strict=True):
        weights = dict(source)
        for i, removed in enumerate(masks):
            apply_layer(weights, i, {"removed": removed, "folds": []})
        count = sum(value.numel() for value in weights.values())
        if count != plan["parameters"]:
            raise ValueError("Unexpected physical budget")
        digest = write_student(weights, config, base, output)
        dump(output / "mapping.json", {
            "mode": case["mode"], "parameters": count, "original_parameters": plan["teacher_parameters"],
            "base_model_sha256": previous["base_model_sha256"], "plan_sha256": sha256(path),
            "reference_mapping_sha256": sha256(prior), "model_sha256": digest,
            "calibration_tokens": 0, "forward_passes": 0, "backward_steps": 0,
            "ranking_seconds_shared": ranking_seconds, "peak_allocated_bytes": memory,
            "elapsed_shared_export_seconds": time.perf_counter() - start,
            "layers": [{"layer": i + 1, "removed": ids} for i, ids in enumerate(masks)],
        })
        print(f"{output.name}: {count} parameters, sha256={digest}", flush=True)


def compare(main, control):
    plans = (study(main), study(control))
    out = []
    for task in plans[0]["development"]:
        runs = [read_run(Path(p["results"]) / task / Path(p["candidate"]).name) for p in plans]
        a, b = (data[task] for _, data in runs)
        if (any(runs[0][0][key] != runs[1][0][key] for key in ("data", "protocol", "tokenizer_sha256", "parameters"))
            or [(r["id"], r["tokens"]) for r in a] != [(r["id"], r["tokens"]) for r in b]):
            raise ValueError(f"Unmatched fixed-budget observations for {task}")
        ppl, delta, lo, hi = relative(a, b)
        out.append({"task": task, "model": plans[0]["mode"], "reference": plans[1]["mode"],
                    "ppl": ppl, "change_percent": delta, "lower": lo, "upper": hi})
    save(main.parent / "causal_paired.csv", out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--unary", type=Path, required=True)
    parser.add_argument("--device", default="cuda:6")
    parser.add_argument("step", choices=("export", "compare"))
    args = parser.parse_args()
    if args.step == "export":
        export(args.plan, args.unary, args.device)
    else:
        compare(args.plan, args.unary)
