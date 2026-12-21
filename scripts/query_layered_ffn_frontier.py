"""Allocate the next zero-text compression budget across a fixed Q/K student."""

import argparse
import json
import time
from pathlib import Path

import torch
from query_layered_frontier import (
    attention_moments,
    attention_self_mass,
    norm_map,
    policy,
    rescale_metric,
    write_student,
)

from drydistill.query_compact import read_weights
from drydistill.single_export import file_hash
from drydistill.single_probe import dump, load
from drydistill.weight_moments import embedding_gaussian, quadrature, swiglu_moments
from drydistill.width_search import optimal_widths

EXPERIMENTS = {
    "tail_local6": ("local", 192),
    "tail_transport6": ("transport", 192),
    "tail_transport5356": ("transport", 64),
    "tail_transport5098": ("transport", 16),
}
BLOCK = 16


def risks(directions, channel_second, metric):
    """E||D_S h_S||² uses all first- and second-order cross terms in the cut."""
    interaction = (directions.T @ metric @ directions) * channel_second
    coherent = interaction.cumsum(0).cumsum(1).diagonal().clamp_min(0)
    independent = interaction.diagonal().cumsum(0)
    # Blend with a diagonal estimate to limit cancellation under model error.
    return torch.cat((coherent.new_zeros(1), 0.5 * (coherent + independent)))


def budgets(costs, average):
    # Groups of 16 preserve a useful matrix tile. Cap each layer at twice the average
    # so a mistaken estimate cannot move the entire budget into a few layers.
    grid = list(range(2 * average // BLOCK + 1))
    options = [grid for _ in costs]
    sampled = [cost[:2 * average + 1:BLOCK].tolist() for cost in costs]
    dropped = optimal_widths(options, sampled, len(costs) * average // BLOCK)
    return [count * BLOCK for count in dropped]


def layer_profile(x, block, nodes, weights, largest):
    gate, up, down = (p.weight.float() for p in (block.mlp.gate_proj, block.mlp.up_proj, block.mlp.down_proj))
    moments = swiglu_moments(gate, up, x, nodes, weights)
    linear = moments.gate_gradient[:, None] * gate + moments.up_gradient[:, None] * up
    output_mean = down @ moments.mean
    regression = down @ linear
    coupled = regression @ x.covariance
    innovation = (moments.second - moments.mean.square() - moments.explained_variance).clamp_min(0)
    output_cov = coupled @ regression.T + (down * innovation) @ down.T
    norm = block.post_feedforward_layernorm
    total = output_mean.square().sum() + output_cov.diagonal().sum() + len(output_mean) * norm.variance_epsilon
    gain = norm.weight.float() * (total / len(output_mean)).clamp_min(1e-20).rsqrt()
    radial = output_mean / total.clamp_min(1e-20)
    tangent = gain[:, None] * (regression - radial[:, None] * (output_mean @ regression))
    directions = gain[:, None] * (down - radial[:, None] * (output_mean @ down))
    priority = moments.second * directions.square().sum(0)
    tail = priority.argsort(stable=True)[:largest]

    affine = linear[tail]
    channel_second = (affine @ x.covariance) @ affine.T
    channel_second.add_(torch.outer(moments.mean[tail], moments.mean[tail]))
    channel_second.diagonal().add_(innovation[tail])
    # Match the reference Gaussian propagation: scale the random output
    # with the RMS estimate and use the Jacobian for local perturbations.
    cross = coupled * gain[:, None]
    cov = x.covariance + output_cov * gain[:, None] * gain + cross + cross.T
    next_x = type(x)(x.mean + output_mean * gain, 0.5 * (cov + cov.T))
    return next_x, (tail.cpu(), directions[:, tail].cpu(), channel_second.cpu(), tangent.cpu())


def profiles(net, largest, context):
    model = net.model
    device = model.embed_tokens.weight.device
    phases = policy(net.config, context, device)
    residual = embedding_gaussian(model.embed_tokens.weight)
    nodes, weights = quadrature(device)
    traces = []
    for block, (phase, multiplier) in zip(model.layers, phases, strict=True):
        attn = block.self_attn
        mass = attention_self_mass(
            residual, attn.q_proj.weight.float(), attn.k_proj.weight.float(),
            attn.q_norm.weight.float(), attn.k_norm.weight.float(), phase, multiplier, net.config.num_attention_heads,
        )
        x, _, ja = attention_moments(residual, block, mass)
        residual, data = layer_profile(x, block, nodes, weights, largest)
        traces.append((*data, ja.cpu()))
    head = net.lm_head.weight.float()
    mean = head.mean(0)
    covariance = head.T @ head - len(head) * torch.outer(mean, mean)
    derivative = norm_map(residual.mean, residual.covariance, model.norm)
    eye = torch.eye(len(mean), device=device)
    metric = rescale_metric(derivative.T @ covariance @ derivative, eye)
    local, transport = [], []
    for _, directions, channel_second, jf, ja in reversed(traces):
        directions, channel_second = directions.to(device), channel_second.to(device)
        local.append(risks(directions, channel_second, eye).cpu())
        transport.append(risks(directions, channel_second, metric).cpu())
        tangent = (eye + jf.to(device)) @ (eye + ja.to(device))
        metric = rescale_metric(tangent.T @ metric @ tangent, eye)
    return [row[0] for row in traces], {"local": list(reversed(local)), "transport": list(reversed(transport))}


def export(args, name, ranks, risk_curves, base_state, base_config, original, analysis_seconds):
    started = time.monotonic()
    mode, average = EXPERIMENTS[name]
    risk = risk_curves[mode]
    removed = budgets(risk, average)
    original_width = base_config["intermediate_size"]
    widths = [original_width - drops for drops in removed]
    config = {**base_config, "intermediate_sizes": widths}
    live = base_state.copy()
    stats = []
    for i, (tail, drops) in enumerate(zip(ranks, removed, strict=True)):
        keep = torch.ones(original_width, dtype=torch.bool)
        keep[tail[:drops]] = False
        for projection in ("gate", "up", "down"):
            key = f"model.layers.{i}.mlp.{projection}_proj.weight"
            live[key] = (live[key][:, keep] if projection == "down" else live[key][keep]).contiguous()
        stats.append({"layer": i + 1, "width": widths[i], "risk": risk[i][drops].item(),
                      "widths_tested": list(range(original_width, original_width - 2 * average - 1, -BLOCK)),
                      "risks_tested": risk[i][:2 * average + 1:BLOCK].tolist()})
    parameters = sum(p.numel() for p in live.values())
    expected = original["parameters"] - 3 * config["hidden_size"] * config["num_hidden_layers"] * average
    if parameters != expected:
        raise ValueError("Variable widths must match the uniform FFN parameter budget")
    model_path = args.output / name
    digest = write_student(live, config, args.teacher, model_path)
    dump(model_path / "mapping.json", {
        "variant": name, "source": str(args.base), "parameters": parameters,
        "source_hashes": {n: file_hash(args.base / n) for n in ("config.json", "mapping.json")},
        "model_sha256": digest, "calibration_tokens": 0, "forward_passes": 0, "backward_steps": 0,
        "phase_context": args.context, "mode": mode, "ffn_widths": widths,
        "original_parameters": 7298011136, "mean_width": original_width - average, "layers": stats,
        "uniform_risk": sum(float(c[average]) for c in risk), "total_risk": sum(row["risk"] for row in stats),
        "analysis_seconds": analysis_seconds, "export_seconds": time.monotonic() - started,
    })
    print("READY", name, parameters, widths, flush=True)


@torch.inference_mode()
def run(args):
    started = time.monotonic()
    net, _ = load("source", {"models": {"source": {"path": str(args.teacher)}}}, args.device)
    cfg = net.config
    original = json.loads((args.base / "mapping.json").read_text())
    base_config = json.loads((args.base / "config.json").read_text())
    if (cfg.model_type, cfg.num_hidden_layers, cfg.intermediate_size, original["parameters"]) != (
        "olmo3", 32, 11008, 6932262912
    ) or base_config["intermediate_size"] != cfg.intermediate_size:
        raise ValueError("Expected OLMo 3 and the frozen Q/K student with the original FFN width")
    ranks, risk_curves = profiles(net, max(2 * EXPERIMENTS[n][1] for n in args.variants), args.context)
    torch.cuda.synchronize(net.device)
    analysis_seconds = time.monotonic() - started
    print("WEIGHTS_LOADED_AND_ANALYZED_SECONDS", analysis_seconds, flush=True)
    del net
    torch.cuda.empty_cache()
    base_state = read_weights(args.base)
    for name in args.variants:
        export(args, name, ranks, risk_curves, base_state, base_config, original, analysis_seconds)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher", type=Path, default=Path("data/models/olmo-base"))
    parser.add_argument("--base", type=Path, default=Path("artifacts/query_compact_frontier/plane_moment_qk_only_5_r9"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--variants", choices=tuple(EXPERIMENTS), nargs="+", default=list(EXPERIMENTS))
    parser.add_argument("--context", type=int, default=2048)
    parser.add_argument("--device", default="cuda")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
