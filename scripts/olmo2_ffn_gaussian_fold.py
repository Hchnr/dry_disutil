"""Fold weak OLMo 2 SwiGLU channels into retained columns using weights alone."""

import argparse
import gc
import json
import time
from pathlib import Path

import torch
from olmo2_plane_validation import load_checkpoint
from query_layered_frontier import write_student

from drydistill.eval_data import sha256
from drydistill.query_compact import read_weights
from drydistill.single_probe import dump
from drydistill.weight_moments import (
    add_attention,
    embedding_gaussian,
    ff_metric_and_residual,
    quadrature,
    swiglu_moments,
)


def joint_second(gate_mean, gate_std, up_mean, gate_cross, up_cross, up_gate, nodes, weights):
    """Integrate E[SiLU(g₀)u₀ SiLU(g₁)u₁] conditional on two Gaussian gates.

    Each row of up_gate indexes an up variable, and each column indexes a gate.
    """
    correlation = (gate_cross / gate_std.prod(-1)).clamp(-0.99999, 0.99999)
    orthogonal = (1 - correlation.square()).sqrt()
    gate_coordinates = up_gate / gate_std[:, None, :]
    along_first, along_second_gate = gate_coordinates.unbind(-1)
    along_second = (along_second_gate - correlation[:, None] * along_first) / orthogonal[:, None]
    conditional_cross = up_cross - along_first.prod(-1) - along_second.prod(-1)
    first, second = nodes[None, :, None], nodes[None, None, :]
    gate_a = gate_mean[:, 0, None, None] + gate_std[:, 0, None, None] * first
    gate_b = gate_mean[:, 1, None, None] + gate_std[:, 1, None, None] * (
        correlation[:, None, None] * first + orthogonal[:, None, None] * second
    )
    conditional_mean = (
        up_mean[:, :, None, None] + along_first[:, :, None, None] * first[:, None]
        + along_second[:, :, None, None] * second[:, None]
    )
    up_product = conditional_mean.prod(1) + conditional_cross[:, None, None]
    product = torch.nn.functional.silu(gate_a) * torch.nn.functional.silu(gate_b) * up_product
    return (product * weights[None, :, None] * weights[None, None, :]).sum((-1, -2))


def pair_second(gate, up, inputs, left, right, nodes, weights):
    ids = torch.stack((left, right), dim=-1)
    g, u = gate[ids], up[ids]
    covariance_g = g @ inputs.covariance
    gate_std = (covariance_g * g).sum(-1).clamp_min(1e-20).sqrt()
    gate_cross = (covariance_g[:, 0] * g[:, 1]).sum(-1)
    up_cross = ((u[:, 0] @ inputs.covariance) * u[:, 1]).sum(-1)
    up_gate = torch.bmm(u, covariance_g.transpose(-1, -2))
    return joint_second(g @ inputs.mean, gate_std, u @ inputs.mean,
                        gate_cross, up_cross, up_gate, nodes, weights)


def select_and_fold(gate, up, moments, inputs, metric, plan, nodes, weights):
    importance = (moments.second * metric).clamp_min(0)
    removed = importance.argsort(stable=True)[:plan["removed_per_layer"]]
    linear = moments.gate_gradient[:, None] * gate + moments.up_gradient[:, None] * up
    approximate = (linear[removed] @ inputs.covariance) @ linear.T
    approximate += moments.mean[removed, None] * moments.mean[None, :]
    norm = moments.second.clamp_min(1e-20).sqrt()
    similarity = approximate.abs() / (norm[removed, None] * norm[None, :])
    similarity[:, removed] = -1
    donors = similarity.argsort(dim=-1, descending=True, stable=True)[:, :plan["shortlist"]]
    left, right = removed[:, None].expand_as(donors).flatten(), donors.flatten()
    cross = pair_second(gate, up, inputs, left, right, nodes, weights).reshape_as(donors)
    cauchy = norm[removed, None] * norm[donors]
    cross = cross.clamp(-cauchy, cauchy)
    cap = plan["donor_cap"] * (metric[donors] / metric[removed, None].clamp_min(1e-20)).sqrt()
    coefficient = cross / (moments.second[donors].clamp_min(1e-20) * (1 + plan["ridge"]))
    coefficient = coefficient.clamp(-cap, cap)
    saved = (2 * coefficient * cross - coefficient.square() * moments.second[donors]) * metric[removed, None]
    if not all(torch.isfinite(item).all() for item in (importance, coefficient, saved)):
        raise FloatingPointError("Nonfinite channel risk or two-channel repair")
    pairs, used, recovered = [], set(), 0.0
    preferences = saved.argsort(dim=-1, descending=True, stable=True).cpu()
    donor_ids, gains, savings = donors.cpu(), coefficient.cpu(), saved.cpu()
    for row, pruned in enumerate(removed.tolist()):
        for column in preferences[row].tolist():
            chosen, benefit = int(donor_ids[row, column]), float(savings[row, column])
            if benefit <= 0:
                break
            if chosen not in used:
                pairs.append([pruned, chosen, float(gains[row, column])])
                used.add(chosen)
                recovered += benefit
                break
    total = float(importance.sum())
    risk = float(importance[removed].sum())
    return {"removed": removed.tolist(), "folds": pairs, "importance_total": total,
            "removed_risk": risk, "recovered_risk": recovered}


def apply_layer(state, index, mapping):
    prefix = f"model.layers.{index}.mlp."
    down_key = prefix + "down_proj.weight"
    full = state[down_key]
    keep = torch.ones(full.shape[1], dtype=torch.bool)
    keep[mapping["removed"]] = False
    retained = keep.nonzero().flatten()
    for name in ("gate", "up"):
        key = prefix + name + "_proj.weight"
        state[key] = state[key].index_select(0, retained)
    down = full.index_select(1, retained)
    for pruned, donor, scale in mapping["folds"]:
        j = torch.searchsorted(retained, donor).item()
        down[:, j] = full[:, donor].float() + scale * full[:, pruned].float()
    state[down_key] = down


@torch.inference_mode()
def export(plan_path, device):
    plan = json.loads(plan_path.read_text())
    teacher, base, output = (Path(plan[key]) for key in ("teacher", "base", "candidate"))
    if output.exists():
        raise ValueError(f"Use a new output directory: {output}")
    started = time.monotonic()
    for name, digest in plan["sources"].items():
        if sha256(name) != digest:
            raise ValueError(f"Frozen input or scorer changed: {name}")
    base_manifest = json.loads((base / "mapping.json").read_text())
    if sha256(base / "model.safetensors") != base_manifest["model_sha256"]:
        raise ValueError("Changed physical starting checkpoint")
    torch.cuda.set_device(device)
    torch.set_float32_matmul_precision("high")
    net = load_checkpoint(teacher, device)
    model_config = net.config
    config = json.loads((base / "config.json").read_text())
    if (model_config.hidden_act != "silu" or model_config.model_type != "olmo2"
        or model_config.intermediate_size != config["intermediate_size"]
        or model_config.num_hidden_layers != config["num_hidden_layers"]
        or config["intermediate_size"] - plan["removed_per_layer"] != plan["width"]):
        raise ValueError("Expected the frozen OLMo 2 layout and FFN width")
    torch.cuda.reset_peak_memory_stats(device)
    marginals = quadrature(device, order=plan["marginal_order"])
    joint = quadrature(device, order=plan["joint_order"])
    residual = embedding_gaussian(net.model.embed_tokens.weight)
    mappings = []
    for i, layer in enumerate(net.model.layers):
        inputs = add_attention(residual, layer, True, self_mass=plan["attention_self_mass"],
                               other_tokens=plan["attention_neighbors"])
        g, u, d = (p.weight.float() for p in (layer.mlp.gate_proj, layer.mlp.up_proj, layer.mlp.down_proj))
        moments = swiglu_moments(g, u, inputs, *marginals)
        metric, residual = ff_metric_and_residual(inputs, inputs, g, u, d, moments, None,
                                                  layer.post_feedforward_layernorm)
        if not torch.isfinite(residual.covariance).all():
            raise FloatingPointError(f"Nonfinite residual covariance at layer {i + 1}")
        result = select_and_fold(g, u, moments, inputs, metric, plan, *joint)
        mappings.append({"layer": i + 1, **result})
        print(f"layer={i + 1:02} folds={len(result['folds'])} "
              f"risk_removed={result['removed_risk'] / result['importance_total']:.6g} "
              f"risk_recovered={result['recovered_risk'] / result['removed_risk']:.6g}", flush=True)
    peak = torch.cuda.max_memory_allocated(device)
    del net, layer, g, u, d, inputs, residual, moments, metric
    gc.collect()
    torch.cuda.empty_cache()
    state = read_weights(base)
    for i, mapping in enumerate(mappings):
        apply_layer(state, i, mapping)
    count = sum(value.numel() for value in state.values())
    if (count != plan["parameters"] or base_manifest["parameters"] != plan["base_parameters"]
        or base_manifest["original_parameters"] != plan["teacher_parameters"]):
        raise ValueError("Unexpected physical parameter count")
    config["intermediate_size"] = plan["width"]
    weights_digest = write_student(state, config, base, output)
    dump(output / "mapping.json", {
        "mode": "bounded_axes_ffn_gaussian_fold", "teacher": str(teacher), "base": str(base),
        "base_model_sha256": base_manifest["model_sha256"], "plan_sha256": sha256(plan_path),
        "parameters": count, "original_parameters": plan["teacher_parameters"], "model_sha256": weights_digest,
        "calibration_tokens": 0, "forward_passes": 0, "backward_steps": 0,
        "peak_allocated_bytes": peak, "construction_seconds": time.monotonic() - started,
        "layers": mappings,
    })
    print(f"export complete: {output}, {count} parameters, sha256={weights_digest}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--device", default="cuda:6")
    args = parser.parse_args()
    export(args.plan, args.device)
