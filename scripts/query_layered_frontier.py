"""Export matched OLMo Q/K and FFN budgets using layer-specific rotary geometry."""

import argparse
import json
import math
import shutil
import time
from copy import deepcopy
from pathlib import Path

import torch
from query_plane_frontier import allocate_planes, cross_rows, projection_names
from safetensors.torch import save_file
from transformers.models.olmo3.modeling_olmo3 import Olmo3RotaryEmbedding

from drydistill.moment_repair import moment_coordinates, ridge_from_features
from drydistill.query_compact import PROJECTION_CONFIGS, query_weights, read_weights
from drydistill.single_export import file_hash
from drydistill.single_probe import dump, load
from drydistill.weight_moments import (
    Gaussian,
    embedding_gaussian,
    ff_metric_and_residual,
    quadrature,
    swiglu_moments,
)

SPECS = {
    "qk6": (106905, 11008, 9, False, False),
    "qk6_fixed": (106905, 11008, 9, False, False),
    "ffn6": (94617, 10880, 9, False, False),
    "cross6": (106905, 11008, 9, True, False),
    "covrms6": (106905, 11008, 9, False, True),
    "covrms6_r17": (106905, 11008, 17, False, True),
    "qk5p5": (97996, 11008, 9, False, False),
    "qk5p5_fixed": (97996, 11008, 9, False, False),
    "cross5p5": (97996, 11008, 9, True, False),
    "covrms5p5": (97996, 11008, 9, False, True),
}
APPEND_WIDTHS = {
    "append10992": 10992, "append10976": 10976, "append10944": 10944,
    "append10880": 10880, "append10816": 10816, "append_moment10816": 10816,
}


def policy(cfg, context, device):
    full = Olmo3RotaryEmbedding(cfg, device=device)
    local_cfg = deepcopy(cfg)
    local_cfg.rope_parameters = {"rope_type": "default", "rope_theta": cfg.rope_parameters["rope_theta"]}
    local = Olmo3RotaryEmbedding(local_cfg, device=device)
    by_type = {"full_attention": full, "sliding_attention": local}
    if float(local.attention_scaling) != 1.0 or local.rope_type != "default":
        raise ValueError("Sliding attention must use the original, unscaled RoPE")
    phase = []
    for kind in cfg.layer_types:
        rope = by_type[kind]
        span = min(context, cfg.sliding_window) if kind == "sliding_attention" else context
        phase.append((rope.inv_freq.float() * span, float(rope.attention_scaling)))
    return phase


def attention_self_mass(x, q, k, qgain, kgain, phase, multiplier, heads):
    """Approximate expected same-position and contextual logits from Gaussian inputs."""
    half = q.shape[0] // (heads * 2)
    q_mean, k_mean = q @ x.mean, k @ x.mean
    q_raw = ((q @ x.covariance) * q).sum(-1) + q_mean.square()
    k_raw = ((k @ x.covariance) * k).sum(-1) + k_mean.square()
    norm = (q_raw.mean() * k_raw.mean() * (2 * half)).clamp_min(1e-20).sqrt()
    q_mean = (q_mean * qgain).reshape(heads, 2, half)
    k_mean = (k_mean * kgain).reshape(heads, 2, half)
    same = (q_mean * k_mean).sum(dim=(1, 2))
    same = same + (((q @ x.covariance) * k).sum(-1) * qgain * kgain).reshape(heads, -1).sum(-1)
    even = (q_mean * k_mean).sum(dim=1)
    odd = q_mean[:, 1] * k_mean[:, 0] - q_mean[:, 0] * k_mean[:, 1]
    expected_cos = torch.sinc(phase / torch.pi)
    expected_sin = (1 - phase.cos()) / phase.clamp_min(1e-10)
    context = (even * expected_cos - odd * expected_sin).sum(-1)
    return float((multiplier**2 * (same - context) / norm - math.log(3)).sigmoid().mean().clamp(0.1, 0.5))


def norm_map(mean, covariance, norm):
    rms = Gaussian(mean, covariance).rms(norm)
    energy = mean.square().sum() + covariance.diagonal().sum() + len(mean) * norm.variance_epsilon
    return torch.diag(rms) - torch.outer(rms * mean, mean) / energy.clamp_min(1e-20)


def attention_moments(x, layer, self_mass):
    attn = layer.self_attn
    transform = attn.o_proj.weight.float() @ attn.v_proj.weight.float()
    mix = self_mass**2 + (1 - self_mass) ** 2 / 8
    mean = transform @ x.mean
    covariance = mix * (transform @ x.covariance @ transform.T)
    rms = Gaussian(mean, covariance).rms(layer.post_attention_layernorm)
    cross = (self_mass * transform * rms[:, None]) @ x.covariance
    next_x = Gaussian(x.mean + rms * mean, x.covariance + covariance * rms[:, None] * rms + cross + cross.T)
    tangent = norm_map(mean, covariance, layer.post_attention_layernorm)
    return next_x, tangent, self_mass * (tangent @ transform)


def ff_jacobian(x, gate, up, down, moments, norm):
    linear = moments.gate_gradient[:, None] * gate + moments.up_gradient[:, None] * up
    projection = down @ linear
    innovation = (moments.second - moments.mean.square() - moments.explained_variance).clamp_min(0)
    covariance = projection @ x.covariance @ projection.T + (down * innovation) @ down.T
    return norm_map(down @ moments.mean, covariance, norm) @ projection


def rescale_metric(metric, eye):
    metric = (metric + metric.T) * 0.5
    return 0.5 * metric / metric.diagonal().mean().clamp_min(1e-20) + 0.5 * eye


def downstream_factors(net, track, dim, heads):
    head_dim = dim // heads
    unembed = net.lm_head.weight.float()
    mean = unembed.mean(0)
    layer = net.model.norm.weight.float()
    metric = (unembed.T @ unembed - len(unembed) * torch.outer(mean, mean)) * layer[:, None] * layer[None, :]
    eye = torch.eye(dim, device=metric.device)
    metric = rescale_metric(metric, eye)
    factors = []
    for block, (jac_ff, jac_att, tangent, normalized_cov) in zip(reversed(net.model.layers), reversed(track), strict=True):
        ff = eye + jac_ff.to(metric.device)
        metric = rescale_metric(ff.T @ metric @ ff, eye)
        output = tangent.to(metric.device) @ block.self_attn.o_proj.weight.float()
        value = block.self_attn.v_proj.weight.float().reshape(heads, head_dim, dim)
        head_out = output.reshape(dim, heads, head_dim).transpose(0, 1)
        out_gram = head_out.mT @ metric @ head_out
        val_gram = value @ normalized_cov.to(metric.device) @ value.mT
        factors.append((out_gram * val_gram).sum(dim=(1, 2)).clamp_min(0).cpu())
        att = eye + jac_att.to(metric.device)
        metric = rescale_metric(att.T @ metric @ att, eye)
    scores = torch.stack(list(reversed(factors)))
    return (scores / scores.mean().clamp_min(1e-20)).sqrt().clamp(0.25, 4)


def analysis(net, context, need_cross, fixed_self_mass=False, need_repair=False):
    device = next(net.parameters()).device
    cfg = net.config
    phases = policy(cfg, context, device)
    residual = embedding_gaussian(net.model.embed_tokens.weight)
    nodes, weights = quadrature(device)
    raw, gains, crosses, gaussian, ffn_scores, masses, track = [], [], [], [], [], [], []
    pre_ffn = []
    shapes = None
    for i, (block, (theta, scale)) in enumerate(zip(net.model.layers, phases, strict=True)):
        attn = block.self_attn
        q, k = attn.q_proj.weight.float(), attn.k_proj.weight.float()
        qg, kg = attn.q_norm.weight.float(), attn.k_norm.weight.float()
        second = residual.covariance + torch.outer(residual.mean, residual.mean)
        second = 0.5 * second / second.diagonal().mean().clamp_min(1e-20)
        second.diagonal().add_(0.5)
        projected = q @ second, k @ second
        raw.append(torch.stack([((p * w).sum(-1).clamp_min(0)) for p, w in zip(projected, (q, k), strict=True)]).cpu())
        crosses.append(torch.stack([cross_rows(p, w, cfg.num_attention_heads) for p, w in zip(projected, (q, k), strict=True)]))
        gains.append(torch.stack((qg, kg)).cpu())
        gaussian.append(second.cpu())
        mass = 0.25 if fixed_self_mass else attention_self_mass(
            residual, q, k, qg, kg, theta, scale, cfg.num_attention_heads
        )
        masses.append(mass)
        x, tangent, att_jacobian = attention_moments(residual, block, mass)
        gate, up, down = (p.weight.float() for p in (block.mlp.gate_proj, block.mlp.up_proj, block.mlp.down_proj))
        moments = swiglu_moments(gate, up, x, nodes, weights)
        norm = block.post_feedforward_layernorm
        metric, residual = ff_metric_and_residual(x, x, gate, up, down, moments, None, norm)
        if need_cross:
            ff = ff_jacobian(x, gate, up, down, moments, norm)
            track.append((ff.cpu(), att_jacobian.cpu(), tangent.cpu(), gaussian[-1]))
        ffn_scores.append((moments.second * metric).cpu())
        if need_repair:
            pre_ffn.append(Gaussian(x.mean.cpu(), x.covariance.cpu()))
        if not torch.isfinite(residual.covariance).all():
            raise RuntimeError(f"Non-finite posterior after layer {i + 1}")
        shapes = (2, cfg.num_attention_heads, 2, len(theta))
    cross_factor = downstream_factors(net, track, cfg.hidden_size, cfg.num_attention_heads) if need_cross else None
    return {
        "raw": torch.stack(raw).reshape(-1, *shapes).double(),
        "gains": torch.stack(gains).reshape(-1, *shapes).double(),
        "cross": torch.stack(crosses).double(),
        "covariances": gaussian,
        "ffn": torch.stack(ffn_scores),
        "phase_cos": torch.stack([torch.sinc(t / torch.pi).square().cpu() for t, _ in phases]).double()[:, None, :],
        "layer_gain": torch.tensor([a**4 for _, a in phases], dtype=torch.float64)[:, None],
        "attention_self_mass": masses,
        "cross_factor": cross_factor,
        "pre_ffn": pre_ffn,
    }


def covariance_rms(weight, gain, remove, rank, second, seed):
    """Retain original output energy projected onto input-covariance-weighted singular modes."""
    keep = (~remove).nonzero(as_tuple=True)[0]
    dropped = weight[remove].float()
    original = dropped.square().sum(0)
    rng = torch.Generator(device=weight.device).manual_seed(seed)
    probe = torch.randn(weight.shape[1], rank + 8, generator=rng, device=weight.device)

    def mul(x):
        return dropped @ (second @ (dropped.T @ x))

    basis = torch.linalg.qr(dropped @ probe).Q
    for _ in range(3):
        basis = torch.linalg.qr(mul(basis)).Q
    reduced = basis.T @ mul(basis)
    _, rotation = torch.linalg.eigh((reduced + reduced.T) * 0.5)
    sketch = (basis @ rotation[:, -(rank - 1):]).T @ dropped
    floored = (original - sketch.square().sum(0)).clamp_min(0).sqrt()
    matrix = torch.cat((weight[keep], sketch.to(weight.dtype), floored[None].to(weight.dtype)))
    return matrix, gain.masked_fill(remove, 0), keep


def write_student(live, metadata, teacher, output):
    output.mkdir(parents=True, exist_ok=True)
    dump(output / "config.json", metadata)
    for filename in ("generation_config.json", "tokenizer_config.json", "tokenizer.json",
                     "merges.txt", "vocab.json", "special_tokens_map.json"):
        if (teacher / filename).is_file():
            shutil.copyfile(teacher / filename, output / filename)
    partial = output / "model.tmp"
    path = output / "model.safetensors"
    save_file(live, partial, metadata={"format": "pt"})
    partial.replace(path)
    return file_hash(path)


def narrow_ffn(state, scores, layer, width):
    keep = scores[layer].argsort(descending=True, stable=True)[:width].sort().values
    for name in ("gate", "up", "down"):
        key = f"model.layers.{layer}.mlp.{name}_proj.weight"
        state[key] = state[key].index_select(1 if name == "down" else 0, keep).contiguous()
    return keep


def export(state, cfg, teacher, output, name, evidence, device, seed):
    started = time.monotonic()
    net_rows, width, rank, downstream, covrepair = SPECS[name]
    metadata = deepcopy(cfg)
    metadata["intermediate_size"] = width
    factor = evidence["layer_gain"]
    if downstream:
        factor = factor * evidence["cross_factor"]
    mask, selected, full, compact = allocate_planes(
        evidence["raw"], evidence["gains"], net_rows, rank, True,
        factor, evidence["cross"], evidence["phase_cos"],
    )
    live = state.copy()
    for field in PROJECTION_CONFIGS.values():
        metadata[field] = []
    notes = []
    for i, names in enumerate(projection_names(cfg["num_hidden_layers"])):
        row = {"layer": i + 1, "type": cfg["layer_types"][i], "self_mass": evidence["attention_self_mass"][i]}
        for j, (name_qk, prefix) in enumerate(zip(PROJECTION_CONFIGS, names, strict=True)):
            remove = mask[i, j].flatten().to(device)
            weight, gain = live[prefix + "_proj.weight"].to(device), live[prefix + "_norm.weight"].to(device)
            if covrepair:
                second = evidence["covariances"][i].to(device)
                result = covariance_rms(weight, gain, remove, rank, second, seed + i)
            else:
                result = query_weights(weight, gain, remove, rank, seed + i, True)
            matrix, new_gain, keep = result
            live[prefix + "_proj.weight"] = matrix.cpu().contiguous()
            live[prefix + "_norm.weight"] = new_gain.cpu().contiguous()
            metadata[PROJECTION_CONFIGS[name_qk]].append({"keep": keep.tolist(), "rank": rank, "diagonal": True})
            row[name_qk + "_removed"] = int(remove.sum())
            raw = weight.float().square().sum(-1)
            row[name_qk + "_removed_raw_fraction"] = float(raw[remove].sum() / raw.sum())
            moment = evidence["raw"][i, j].flatten()
            row[name_qk + "_removed_moment_fraction"] = float(moment[remove.cpu()].sum() / moment.sum())
        if width < cfg["intermediate_size"]:
            narrow_ffn(live, evidence["ffn"], i, width)
        notes.append(row)
    count = sum(p.numel() for p in live.values())
    teacher_count = sum(p.numel() for p in state.values())
    expected = teacher_count - cfg["hidden_size"] * (
        net_rows + 3 * (cfg["intermediate_size"] - width) * cfg["num_hidden_layers"]
    )
    if count != expected:
        raise ValueError("Physical tensor count does not equal the requested budget")
    digest = write_student(live, metadata, teacher, output)
    dump(output / "mapping.json", {
        "source": str(teacher),
        "source_hashes": {n: file_hash(teacher / n) for n in ("config.json", "source.json")},
        "variant": name, "parameters": count, "original_parameters": teacher_count,
        "net_qk_rows": net_rows, "ffn_width": width, "rms_rank": rank, "covariance_rms": covrepair,
        "cross_layer_factor": downstream, "calibration_tokens": 0, "forward_passes": 0, "backward_steps": 0,
        "model_sha256": digest, "rope_energy_factor_by_layer": evidence["layer_gain"].flatten().tolist(),
        "phase_context": evidence["context"], "layers": notes,
        "predicted_fraction_removed": float((full - compact).sum() / full.sum()),
        "selected_planes": int(selected.sum()), "construction_and_export_seconds": time.monotonic() - started,
    })
    print("READY", name, count, flush=True)


def append_ffn(state, cfg, teacher, base, output, name, evidence, device):
    started = time.monotonic()
    metadata = json.loads((base / "config.json").read_text())
    origin = json.loads((base / "mapping.json").read_text())
    if metadata["intermediate_size"] != cfg["intermediate_size"] or origin["parameters"] != 6932262912:
        raise ValueError("Expected the previous frozen 5.0116% compact-Q/K base")
    width = APPEND_WIDTHS[name]
    metadata["intermediate_size"] = width
    live = state.copy()
    diagnostics = []
    repair = name.startswith("append_moment")
    if repair:
        nodes, weights = quadrature(device)
    for layer in range(cfg["num_hidden_layers"]):
        keep = narrow_ffn(live, evidence["ffn"], layer, width)
        if repair:
            prefix = f"model.layers.{layer}.mlp"
            gate, up, down = (state[f"{prefix}.{p}_proj.weight"].to(device) for p in ("gate", "up", "down"))
            x = evidence["pre_ffn"][layer]
            x = Gaussian(x.mean.to(device), x.covariance.to(device))
            moments = swiglu_moments(gate.float(), up.float(), x, nodes, weights)
            phi, innovation, jitter = moment_coordinates(gate, up, x, moments)
            keep = keep.to(device)
            fitted, detail = ridge_from_features(phi, innovation, down, keep, 0.1)
            live[f"{prefix}.down_proj.weight"] = torch.lerp(down[:, keep].float(), fitted.float(), 0.5).to(down.dtype).cpu()
            diagnostics.append({"layer": layer + 1, "covariance_jitter": jitter, **detail})
    count = sum(p.numel() for p in live.values())
    if count != origin["parameters"] - 3 * cfg["hidden_size"] * cfg["num_hidden_layers"] * (cfg["intermediate_size"] - width):
        raise ValueError("Unexpected retained FFN shapes after narrowing")
    digest = write_student(live, metadata, teacher, output)
    dump(output / "mapping.json", {
        "source": str(base), "source_hashes": {n: file_hash(base / n) for n in ("config.json", "mapping.json")},
        "variant": name, "parameters": count, "original_parameters": 7298011136,
        "net_qk_rows": origin["net_removed_qk_rows"], "ffn_width": width, "rms_rank": origin["rms_rank"],
        "calibration_tokens": 0, "forward_passes": 0, "backward_steps": 0,
        "model_sha256": digest, "phase_context": evidence["context"],
        "ffn_moment_repair": diagnostics,
        "construction_and_export_seconds": time.monotonic() - started,
    })
    print("READY", name, count, flush=True)


@torch.inference_mode()
def run(args):
    model, _ = load("source", {"models": {"source": {"path": str(args.teacher)}}}, args.device)
    cfg = json.loads((args.teacher / "config.json").read_text())
    if model.config.model_type != "olmo3" or model.config.num_attention_heads != model.config.num_key_value_heads:
        raise ValueError("Expected OLMo 3 MHA")
    append = {name in APPEND_WIDTHS for name in args.variants}
    if len(append) != 1 or append.pop() != bool(args.append_ffn_base):
        raise ValueError("Run append-only FFN scans separately with --append-ffn-base")
    start = time.monotonic()
    fixed = {name.endswith("_fixed") for name in args.variants}
    if len(fixed) != 1:
        raise ValueError("Build fixed and layer-estimated attention masses in separate passes")
    evidence = analysis(
        model, args.context, any(SPECS[name][3] for name in args.variants if name in SPECS),
        fixed.pop(), any(name.startswith("append_moment") for name in args.variants),
    )
    evidence["context"] = args.context
    print("WEIGHT_ONLY_ANALYSIS_SECONDS", time.monotonic() - start, flush=True)
    state = read_weights(args.append_ffn_base) if args.append_ffn_base else {
        name: tensor.cpu().contiguous() for name, tensor in model.state_dict().items()
    }
    del model
    torch.cuda.empty_cache()
    for name in args.variants:
        if args.append_ffn_base:
            append_ffn(state, cfg, args.teacher, args.append_ffn_base, args.output / name, name, evidence, args.device)
        else:
            export(state, cfg, args.teacher, args.output / name, name, evidence, args.device, args.seed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher", type=Path, default=Path("data/models/olmo-base"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--variants", choices=tuple(SPECS) + tuple(APPEND_WIDTHS), nargs="+", required=True)
    parser.add_argument("--append-ffn-base", type=Path)
    parser.add_argument("--device", default="cuda:3")
    parser.add_argument("--context", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=20261218)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
