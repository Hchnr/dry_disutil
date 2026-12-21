"""Rank OLMo 3 32B FFN channels with GQA and marginal-only propagated states."""

import argparse
import json
import statistics
import time
from pathlib import Path

import torch
from olmo2_ffn_diagonal_propagation import Marginals, embedding_marginals, ffn_marginals, swiglu_marginals
from olmo32b_ffn_profiles import SELF_MASS
from query_layered_ffn_frontier import budgets
from safetensors.torch import load_file, save_file
from score_sharded_olmo_qk import load_sharded, verify_payload

from drydistill.eval_data import sha256
from drydistill.eval_run import save
from drydistill.weight_moments import (
    Gaussian,
    add_attention,
    embedding_gaussian,
    ff_metric_and_residual,
    quadrature,
    swiglu_moments,
)

STRESS_AVERAGE = 528
NEIGHBORS = 8
CHUNK = 8192
WARMUP_PAIRS = 1
TIMED_PAIRS = 3
MODES = ("diagonal_local", "diagonal_dual")


def gqa_transform(layer):
    attn = layer.self_attn
    value = attn.v_proj.weight.float().reshape(-1, attn.head_dim, attn.v_proj.in_features)
    repeated = value.repeat_interleave(attn.num_key_value_groups, dim=0).flatten(0, 1)
    return attn.o_proj.weight.float() @ repeated


def attention_stats(inputs, layer):
    transform = gqa_transform(layer)
    mean = transform @ inputs.mean
    mix = SELF_MASS**2 + (1 - SELF_MASS) ** 2 / NEIGHBORS
    variance = mix * (transform.square() @ inputs.variance)
    return transform, mean, variance


def attention_marginals(inputs, layer):
    transform, mean, variance = attention_stats(inputs, layer)
    gain = Marginals(mean, variance).rms_gain(layer.post_attention_layernorm)
    cross = SELF_MASS * transform.diagonal() * inputs.variance * gain
    return Marginals(
        inputs.mean + mean * gain, (inputs.variance + variance * gain.square() + 2 * cross).clamp_min(0)
    )


def local_ranking(model, widths, diagonal):
    embed = model.model.embed_tokens.weight
    inputs = embedding_marginals(embed, CHUNK) if diagonal else embedding_gaussian(embed, CHUNK)
    mask = torch.zeros((len(widths), model.config.intermediate_size), dtype=torch.bool)
    for i, (block, width) in enumerate(zip(model.model.layers, widths, strict=True)):
        device = block.mlp.gate_proj.weight.device
        gate, up, down = (
            p.weight.float() for p in (block.mlp.gate_proj, block.mlp.up_proj, block.mlp.down_proj)
        )
        rule = quadrature(device)
        if diagonal:
            inputs = Marginals(inputs.mean.to(device), inputs.variance.to(device))
            mid = attention_marginals(inputs, block)
            moments = swiglu_marginals(gate, up, mid, *rule)
            influence, inputs = ffn_marginals(mid, gate, up, down, moments, block.post_feedforward_layernorm)
        else:
            inputs = Gaussian(inputs.mean.to(device), inputs.covariance.to(device))
            mid = add_attention(inputs, block, True, self_mass=SELF_MASS, other_tokens=NEIGHBORS)
            moments = swiglu_moments(gate, up, mid, *rule)
            influence, inputs = ff_metric_and_residual(
                mid, mid, gate, up, down, moments, None, block.post_feedforward_layernorm
            )
        priority = (moments.second * influence).clamp_min(0)
        if not torch.isfinite(priority).all():
            raise ValueError(f"Nonfinite fixed-width FFN ranking at layer {i + 1}")
        count = model.config.intermediate_size - width
        mask[i, priority.argsort(stable=True)[:count].cpu()] = True
    return mask


def normalize_metric(weights):
    return 0.5 * weights / weights.mean().clamp_min(1e-20) + 0.5


def pull_diagonal(transform, mean, variance, metric, norm, residual_mass):
    """Treat the upstream output metric as diagonal when pulling back through a residual Jacobian."""
    marginal = Marginals(mean, variance)
    gain = marginal.rms_gain(norm)
    energy = mean.square().sum() + variance.sum() + len(mean) * norm.variance_epsilon
    radial = mean / energy.clamp_min(1e-20)
    tangent = residual_mass * gain[:, None] * (transform - radial[:, None] * (mean @ transform))
    tangent.diagonal().add_(1)
    return normalize_metric(tangent.square().T @ metric)


def head_diagonal(head, marginals, norm):
    center = head.mean(0, dtype=torch.float32)
    gain = marginals.rms_gain(norm)
    energy = (marginals.mean.square() + marginals.variance).sum() + len(gain) * norm.variance_epsilon
    radial = marginals.mean / energy.clamp_min(1e-20)
    result = torch.zeros_like(gain)
    for chunk in head.split(CHUNK):
        scaled = (chunk.float() - center) * gain
        projected = scaled - (scaled @ marginals.mean)[:, None] * radial
        result += projected.square().sum(0)
    return normalize_metric(result)


def ffn_dual(mid, block, metric):
    gate, up, down = (p.weight.float() for p in (block.mlp.gate_proj, block.mlp.up_proj, block.mlp.down_proj))
    moments = swiglu_marginals(gate, up, mid, *quadrature(mid.mean.device))
    linear = moments.gate_gradient[:, None] * gate + moments.up_gradient[:, None] * up
    transform = down @ linear
    innovation = (moments.second - moments.mean.square() - moments.explained_variance).clamp_min(0)
    mean = down @ moments.mean
    variance = transform.square() @ mid.variance + down.square() @ innovation
    norm = block.post_feedforward_layernorm
    rms = Marginals(mean, variance).rms_gain(norm)
    energy = mean.square().sum() + variance.sum() + len(mean) * norm.variance_epsilon
    radial = mean / energy.clamp_min(1e-20)
    out_direction = rms[:, None] * (down - radial[:, None] * (mean @ down))
    direction_square = out_direction.square()
    local = (moments.second * direction_square.sum(0)).clamp_min(0)
    transported = (moments.second * (direction_square.T @ metric)).clamp_min(0)
    return local, transported, pull_diagonal(transform, mean, variance, metric, norm, 1.0)


def dual_ranking(model):
    residual = embedding_marginals(model.model.embed_tokens.weight, CHUNK)
    traces = []
    for block in model.model.layers:
        device = block.mlp.gate_proj.weight.device
        inputs = Marginals(residual.mean.to(device), residual.variance.to(device))
        mid = attention_marginals(inputs, block)
        gate, up, down = (
            p.weight.float() for p in (block.mlp.gate_proj, block.mlp.up_proj, block.mlp.down_proj)
        )
        moments = swiglu_marginals(gate, up, mid, *quadrature(device))
        _, residual = ffn_marginals(mid, gate, up, down, moments, block.post_feedforward_layernorm)
        traces.append(
            (
                Marginals(inputs.mean.cpu(), inputs.variance.cpu()),
                Marginals(mid.mean.cpu(), mid.variance.cpu()),
            )
        )
    head = model.lm_head.weight
    metric = head_diagonal(
        head, Marginals(residual.mean.to(head.device), residual.variance.to(head.device)), model.model.norm
    )
    ranks, costs = [], []
    for block, (inputs_cpu, mid_cpu) in zip(reversed(model.model.layers), reversed(traces), strict=True):
        device = block.mlp.gate_proj.weight.device
        inputs = Marginals(inputs_cpu.mean.to(device), inputs_cpu.variance.to(device))
        mid = Marginals(mid_cpu.mean.to(device), mid_cpu.variance.to(device))
        local, transported, metric = ffn_dual(mid, block, metric.to(device))
        priority = torch.maximum(local, transported)
        if not torch.isfinite(priority).all():
            raise ValueError("Nonfinite dual-objective FFN ranking")
        ranks.append(priority.argsort(stable=True)[: 2 * STRESS_AVERAGE].cpu())
        costs.append(torch.cat((priority.new_zeros(1), priority[ranks[-1].to(device)].cumsum(0))).cpu())
        a, mean, variance = attention_stats(inputs, block)
        metric = pull_diagonal(a, mean, variance, metric, block.post_attention_layernorm, SELF_MASS)
    ranks, costs = list(reversed(ranks)), list(reversed(costs))
    counts = budgets(costs, STRESS_AVERAGE)
    mask = torch.zeros((len(counts), model.config.intermediate_size), dtype=torch.bool)
    for i, (count, order) in enumerate(zip(counts, ranks, strict=True)):
        mask[i, order[:count]] = True
    if int(mask.sum()) != len(mask) * STRESS_AVERAGE:
        raise ValueError("Dual-objective DP missed the predeclared stress budget")
    return mask, [
        {"removed": change, "dual_cost": float(costs[i][change])} for i, change in enumerate(counts)
    ]


def sync(devices):
    for device in devices:
        torch.cuda.synchronize(device)


def matched_timing(model, widths, devices):
    observations, selections = [], {}
    for run in range(WARMUP_PAIRS + TIMED_PAIRS):
        methods = ("full", "diagonal") if run % 2 == 0 else ("diagonal", "full")
        for method in methods:
            sync(devices)
            for device in devices:
                torch.cuda.reset_peak_memory_stats(device)
            resident = [torch.cuda.memory_allocated(device) for device in devices]
            started = time.perf_counter()
            mask = local_ranking(model, widths, method == "diagonal")
            sync(devices)
            seconds = time.perf_counter() - started
            peak = [
                torch.cuda.max_memory_allocated(device) - baseline
                for device, baseline in zip(devices, resident, strict=True)
            ]
            if method in selections and not selections[method].equal(mask):
                raise ValueError(f"Alternating benchmark produced an unstable ranking for {method}")
            selections[method] = mask
            if run >= WARMUP_PAIRS:
                observations.append(
                    {"pair": run, "method": method, "wall_seconds": seconds, "incremental_peak_bytes": peak}
                )
            print("Resident 32B FFN ranking", run, method, seconds, peak, flush=True)
    return selections, observations


@torch.inference_mode()
def measure(args):
    plan = json.loads(args.original_freeze.read_text())
    base = json.loads(args.base_result.read_text())["holdout"]
    main_result = json.loads(args.full_result.read_text())["holdout"]
    old = json.loads(args.full_profile.read_text())
    if (
        not base["all_cohorts_pass"]
        or not main_result["all_cohorts_pass"]
        or base["overlay_sha256"] != sha256(args.base_overlay)
        or old["mask_sha256"] != sha256(args.full_mask)
    ):
        raise ValueError("Expected the original 1.703% Q/K anchor and verified 2.999868% profile")
    for name, digest in plan["source_files"].items():
        if sha256(args.source / name) != digest:
            raise ValueError(f"Changed original weight source file {name}")
    verify_payload(args.source, plan["weights"])
    model = load_sharded(args.source, plan["devices"], plan["split_at"], args.base_overlay.parent)
    if sum(p.numel() for p in model.parameters()) != base["parameters"]:
        raise ValueError("The Q/K anchor has the wrong physical parameter count")
    widths = [row["width"] for row in old["layers"]]
    actual = load_file(args.full_mask)["remove"]
    selections, timings = matched_timing(model, widths, plan["devices"])
    full, diag = selections["full"], selections["diagonal"]
    if (actual.sum(1) != diag.sum(1)).any() or (full.sum(1) != diag.sum(1)).any():
        raise ValueError("The fixed-width diagnostic changed an original layer budget")
    methods = {name: [r for r in timings if r["method"] == name] for name in ("full", "diagonal")}
    profile = {
        "scope": "Resident strict two-device BF16 anchor; fixed width; embeddings, analytic propagation and sorting",
        "devices": plan["devices"],
        "device_names": [torch.cuda.get_device_name(d) for d in plan["devices"]],
        "timings": timings,
        "median_seconds": {
            name: statistics.median(r["wall_seconds"] for r in rows) for name, rows in methods.items()
        },
        "full_old_mask_exact": full.equal(actual),
        "full_old_mask_shared": int((full & actual).sum()),
        "diagonal_old_mask_shared": int((diag & actual).sum()),
        "fixed_deleted_count": int(actual.sum()),
        "resident_state_elements_per_layer": {
            "full": model.config.hidden_size**2 + model.config.hidden_size,
            "diagonal": 2 * model.config.hidden_size,
        },
    }
    save(args.output / "timing.json", profile)
    stress, costs = dual_ranking(model)
    original = base["parameters"] + base["removed_parameters"]
    mask_by_mode = dict(zip(MODES, (diag, stress), strict=True))
    for name, mask in mask_by_mode.items():
        mask_path = args.output / f"{name}_mask.safetensors"
        save_file({"remove": mask}, mask_path)
        removed = int(mask.sum()) * model.config.hidden_size * 3
        still = base["parameters"] - removed
        layers = [
            {
                "layer": i + 1,
                "width": model.config.intermediate_size - int(mask[i].sum()),
                "removed": int(mask[i].sum()),
                "old_mask_overlap": int((mask[i] & actual[i]).sum()),
            }
            for i in range(len(mask))
        ]
        if name == "diagonal_dual":
            for entry, detail in zip(layers, costs, strict=True):
                entry.update(detail)
        save(
            args.output / f"{name}_profile.json",
            {
                "source_sha256": sha256(args.source / "source.json"),
                "original_32b_freeze_sha256": sha256(args.original_freeze),
                "base_overlay_sha256": sha256(args.base_overlay),
                "base_result_sha256": sha256(args.base_result),
                "full_3pct_result_sha256": sha256(args.full_result),
                "full_3pct_mask_sha256": sha256(args.full_mask),
                "mask_sha256": sha256(mask_path),
                "timing_sha256": sha256(args.output / "timing.json"),
                "original_parameters": original,
                "base_parameters": base["parameters"],
                "expected_parameters": still,
                "expected_fraction_saved": (original - still) / original,
                "added_ffn_parameters_removed": removed,
                "calibration_tokens": 0,
                "model_forward_passes": 0,
                "model_backward_passes": 0,
                "mode": name,
                "layers": layers,
            },
        )
        print(
            "FROZEN_MASK_CANDIDATE", name, still, "saved fraction", (original - still) / original, flush=True
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--base-overlay", type=Path, required=True)
    parser.add_argument("--base-result", type=Path, required=True)
    parser.add_argument("--original-freeze", type=Path, required=True)
    parser.add_argument("--full-result", type=Path, required=True)
    parser.add_argument("--full-profile", type=Path, required=True)
    parser.add_argument("--full-mask", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_float32_matmul_precision("high")
    measure(args)
