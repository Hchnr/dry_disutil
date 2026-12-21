"""Build an exact-budget Q/K plane checkpoint from weight-only logit energies."""

import argparse
import json
import shutil
from pathlib import Path

import torch
from safetensors.torch import save_file
from transformers import AutoConfig
from transformers.models.olmo3.modeling_olmo3 import Olmo3RotaryEmbedding

from drydistill.query_compact import PROJECTION_CONFIGS, query_weights, read_weights
from drydistill.single_export import file_hash
from drydistill.single_probe import dump, load
from drydistill.weight_moments import (
    add_attention,
    embedding_gaussian,
    ff_metric_and_residual,
    quadrature,
    swiglu_moments,
)

BASE_GAIN = 0.001


def phase_averaged_energy(weighted, cross=None, cosine=None):
    """Expected squared bilinear logit over independent inputs and relative phase."""
    plane_energy = weighted.sum(dim=3)
    average = 0.5 * plane_energy[:, 0] * plane_energy[:, 1]
    if cosine is None:
        return average
    q, k = weighted[:, 0], weighted[:, 1]
    difference = (q[:, :, 0] - q[:, :, 1]) * (k[:, :, 0] - k[:, :, 1]) + 4 * cross[:, 0] * cross[:, 1]
    return (average + 0.5 * cosine * difference).clamp_min(0)


def normalized_logit_energy(raw, gains, denominator, retained, cross, cosine):
    weighted = raw * gains.square() * retained / denominator
    if cross is not None:
        cross = cross * gains.prod(dim=3) * retained.all(dim=3) / denominator.squeeze(dim=3)
    return phase_averaged_energy(weighted, cross, cosine)


def allocate_planes(raw, gains, net_removed_rows, rank, rms_guard, output_factor=None, cross=None, cosine=None):
    """Fill the remaining row budget with whole rotary planes beyond the gain baseline."""
    layers, _, heads, pair_size, _ = raw.shape
    if pair_size != 2 or raw.shape != gains.shape:
        raise ValueError("Expected [layer, projection, head, rotary half, coordinate]")
    base = gains.abs() < BASE_GAIN
    remaining = ~base
    denominator = raw.sum(dim=(2, 3, 4), keepdim=True)
    if (denominator <= 0).any():
        raise ValueError("Empty projection weight energy")
    logit = normalized_logit_energy(raw, gains, denominator, remaining, cross, cosine)
    full_logit = normalized_logit_energy(raw, gains, denominator, torch.ones_like(base), cross, cosine)
    if rms_guard:
        # First-order RMS sensitivity under isotropic inputs. The rank-one
        # diagonal correction handles the mean. Deleted row energy guards
        # uncertainty from off-diagonal covariance.
        fraction = (raw * remaining / denominator).sum(dim=3)
        mean_score = full_logit.sum(dim=(1, 2))
        rms = 0.5 * (fraction[:, 0].square() + fraction[:, 1].square())
        priority = logit + rms * mean_score[:, None, None]
    else:
        priority = logit
    if output_factor is not None:
        priority = priority * output_factor[:, :, None]
    cost = remaining.sum(dim=(1, 3))
    order = (priority / cost.clamp_min(1)).flatten().argsort(stable=True)
    target = net_removed_rows + rank * 2 * layers - int(base.sum())
    if target < 0 or (base.sum(dim=(2, 3, 4)) <= rank).any():
        raise ValueError("Target or RMS repair conflicts with the baseline mask")
    # Keep eight originally active planes per head where the baseline permits.
    active = (remaining.any(dim=3).all(dim=1)).tolist()
    left = [[sum(plane) for plane in layer] for layer in active]
    selected = torch.zeros_like(cost, dtype=torch.bool)
    flat_cost = cost.flatten().tolist()
    planes_per_head = cost.shape[-1]
    chosen = []
    ordered = order.tolist()
    for position in ordered:
        if target == 0:
            break
        rows = flat_cost[position]
        if rows == 0 or rows > target:
            continue
        layer, index = divmod(position, heads * planes_per_head)
        head, plane = divmod(index, planes_per_head)
        if active[layer][head][plane]:
            if left[layer][head] <= 8:
                continue
            left[layer][head] -= 1
        selected[layer, head, plane] = True
        chosen.append((layer, head, plane))
        target -= rows
    if target:
        # Greedy packing can leave one to three rows. A swap retains the whole-plane
        # constraint and keeps the physical budget equal across compensation ranks.
        available = {rows: [] for rows in range(1, 5)}
        for position in ordered:
            if flat_cost[position] == 0:
                continue
            layer, index = divmod(position, heads * planes_per_head)
            head, plane = divmod(index, planes_per_head)
            if not selected[layer, head, plane]:
                available[flat_cost[position]].append((layer, head, plane))
        for previous in reversed(chosen):
            old_layer, old_head, old_plane = previous
            required = target + int(cost[previous])
            for layer, head, plane in available.get(required, ()):
                refunded = (old_layer, old_head) == (layer, head) and active[old_layer][old_head][old_plane]
                if active[layer][head][plane] and left[layer][head] + int(refunded) <= 8:
                    continue
                selected[previous] = False
                selected[layer, head, plane] = True
                target = 0
                break
            if not target:
                break
    if target:
        raise ValueError(f"Exact global row budget is unreachable: remaining {target}")
    mask = base | selected[:, None, :, None, :]
    if mask.all(dim=4).all(dim=3).all(dim=2).any():
        raise ValueError("Discarding an entire projection is unsupported")
    compact_logit = normalized_logit_energy(raw, gains, denominator, ~mask, cross, cosine)
    return mask, selected, full_logit, compact_logit


def projection_names(layers):
    return [
        [f"model.layers.{i}.self_attn.{name}" for name in PROJECTION_CONFIGS]
        for i in range(layers)
    ]


def cross_rows(projected, weight, heads):
    w = weight.reshape(heads, 2, -1, weight.shape[-1])
    p = projected.reshape_as(w)
    return (p[:, 0] * w[:, 1]).sum(-1).cpu()


def moment_energies(source, device, mix, phase):
    """Estimate raw Q/K second moments from checkpoint-only residual statistics."""
    cfg = {"models": {"source": {"path": str(source)}}}
    net, _ = load("source", cfg, device)
    residual = embedding_gaussian(net.model.embed_tokens.weight)
    nodes, weights = quadrature(device)
    estimates, crosses = [], []
    for layer in net.model.layers:
        second_moment = residual.covariance + torch.outer(residual.mean, residual.mean)
        second_moment = second_moment * (mix / second_moment.diagonal().mean())
        second_moment.diagonal().add_(1 - mix)
        rows = (layer.self_attn.q_proj.weight.float(), layer.self_attn.k_proj.weight.float())
        projected = [w @ second_moment for w in rows]
        estimates.append(torch.stack([(p * w).sum(-1).clamp_min(0).cpu() for p, w in zip(projected, rows, strict=True)]))
        if phase:
            crosses.append(torch.stack([
                cross_rows(p, w, net.config.num_attention_heads) for p, w in zip(projected, rows, strict=True)
            ]))
        residual = add_attention(residual, layer, post_norm=True, self_mass=0.25)
        gate, up, down = (p.weight.float() for p in (layer.mlp.gate_proj, layer.mlp.up_proj, layer.mlp.down_proj))
        moments = swiglu_moments(gate, up, residual, nodes, weights)
        _, residual = ff_metric_and_residual(
            residual, residual, gate, up, down, moments, None, layer.post_feedforward_layernorm
        )
    return torch.stack(estimates), torch.stack(crosses) if crosses else None


def output_factors(state, layers, heads, head_dim, device):
    """Per-head squared V/O operator energy under the learned output norm gain."""
    factors = []
    for layer in range(layers):
        block = f"model.layers.{layer}"
        value = state[block + ".self_attn.v_proj.weight"].to(device, torch.float32)
        out = state[block + ".self_attn.o_proj.weight"].to(device, torch.float32)
        gain = state[block + ".post_attention_layernorm.weight"].to(device, torch.float32)
        value = value.reshape(heads, head_dim, -1)
        out = (gain[:, None] * out).reshape(len(gain), heads, head_dim).transpose(0, 1)
        spectral_energy = ((value @ value.mT) * (out.mT @ out)).sum(dim=(-1, -2)).clamp_min(0)
        factors.append((spectral_energy / spectral_energy.mean().clamp_min(1e-30)).cpu().double())
    return torch.stack(factors)


@torch.inference_mode()
def run(args):
    if args.rank < 1:
        raise ValueError("At least one diagonal RMS row is required")
    if args.source.resolve() == args.output.resolve():
        raise ValueError("Keep the source checkpoint intact")
    config = json.loads((args.source / "config.json").read_text())
    if config["model_type"] != "olmo3" or any(config.get(k) is not None for k in PROJECTION_CONFIGS.values()):
        raise ValueError("Expected OLMo 3 without previous Q/K compression")
    h = config["num_attention_heads"]
    if config["num_key_value_heads"] != h:
        raise ValueError("The plane score currently assumes one Key head for every Query head")
    head_dim = config.get("head_dim") or config["hidden_size"] // h
    state = read_weights(args.source)
    source_parameters = sum(t.numel() for t in state.values())
    names = projection_names(config["num_hidden_layers"])
    weights = [torch.stack([state[p + "_proj.weight"].float().square().sum(-1) for p in layer]) for layer in names]
    gains = [torch.stack([state[p + "_norm.weight"].float() for p in layer]) for layer in names]
    euclidean = torch.stack(weights).reshape(len(names), 2, h, 2, head_dim // 2).double()
    gain = torch.stack(gains).reshape_as(euclidean).double()
    raw = euclidean
    cross, cosine = None, None
    if args.phase_context:
        rope_cfg = AutoConfig.from_pretrained(args.source, local_files_only=True)
        inv_freq = Olmo3RotaryEmbedding(rope_cfg).inv_freq.double()
        cosine = torch.sinc(inv_freq * args.phase_context / torch.pi).square()
    if args.moment_prior:
        estimates, cross = moment_energies(args.source, args.device, args.moment_prior, args.phase_context)
        raw = estimates.reshape_as(euclidean).double()
    elif args.phase_context:
        cross = torch.stack([torch.stack([
            cross_rows(state[p + "_proj.weight"].float(), state[p + "_proj.weight"].float(), h)
            for p in layer
        ]) for layer in names])
    factor = output_factors(state, len(names), h, head_dim, args.device) if args.head_output else None
    mask, selected, teacher_plane_energy, compact_plane_energy = allocate_planes(
        raw, gain, args.net_rows, args.rank, args.rms_guard, factor, cross, cosine
    )
    predicted_before = float(teacher_plane_energy.sum())
    predicted_after = float(compact_plane_energy.sum())
    stats = {
        "new_planes": int(selected.sum()),
        "relative_joint_logit_energy_removed": 1 - predicted_after / predicted_before,
        "relative_raw_qk_energy_removed": float(euclidean[mask].sum() / euclidean.sum()),
        "layers": [],
    }
    for name in PROJECTION_CONFIGS:
        config[PROJECTION_CONFIGS[name]] = []
    for i, layer in enumerate(names):
        row = {"layer": i + 1}
        for j, (name, prefix) in enumerate(zip(PROJECTION_CONFIGS, layer, strict=True)):
            key, gain_key = prefix + "_proj.weight", prefix + "_norm.weight"
            remove = mask[i, j].flatten().to(args.device)
            weight, gain = state[key].to(args.device), state[gain_key].to(args.device)
            compact, compact_gain, keep = query_weights(weight, gain, remove, args.rank, args.seed + i, True)
            state[key], state[gain_key] = compact.cpu().contiguous(), compact_gain.cpu().contiguous()
            config[PROJECTION_CONFIGS[name]].append({"keep": keep.tolist(), "rank": args.rank, "diagonal": True})
            row[name + "_removed"] = int(remove.sum())
            row[name + "_removed_raw_share"] = float(euclidean[i, j][mask[i, j]].sum() / euclidean[i, j].sum())
        stats["layers"].append(row)
    parameters = sum(t.numel() for t in state.values())
    if parameters != source_parameters - args.net_rows * config["hidden_size"]:
        raise ValueError("The physical student does not satisfy the exact row budget")
    args.output.mkdir(parents=True, exist_ok=True)
    dump(args.output / "config.json", config)
    for name in ("generation_config.json", "tokenizer_config.json", "tokenizer.json", "merges.txt",
                 "vocab.json", "chat_template.jinja", "special_tokens_map.json"):
        if (args.source / name).exists():
            shutil.copyfile(args.source / name, args.output / name)
    path = args.output / "model.safetensors"
    partial = path.with_suffix(".tmp")
    save_file(state, partial, metadata={"format": "pt"})
    partial.replace(path)
    dump(args.output / "mapping.json", {
        "source": str(args.source),
        "source_hashes": {name: file_hash(args.source / name) for name in ("config.json", "source.json", "mapping.json")
                          if (args.source / name).is_file()},
        "parameters": parameters,
        "original_parameters": source_parameters,
        "net_removed_qk_rows": args.net_rows,
        "calibration_tokens": 0,
        "forward_passes": 0,
        "backward_steps": 0,
        "model_sha256": file_hash(path),
        "rms_rank": args.rank,
        "rms_guard": args.rms_guard,
        "moment_prior_mix": args.moment_prior,
        "head_output_weight": args.head_output,
        "phase_context": args.phase_context,
        "seed": args.seed,
        "baseline_gain_cutoff": BASE_GAIN,
        "statistics": stats,
    })
    print(f"READY {args.output} {parameters:,}  weight-only plane statistics {stats['new_planes']:,}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--rank", type=int, default=1)
    parser.add_argument("--net-rows", type=int, default=77006)
    parser.add_argument("--rms-guard", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--moment-prior", type=float, default=0)
    parser.add_argument("--head-output", action="store_true")
    parser.add_argument("--phase-context", type=int, default=0)
    parser.add_argument("--seed", type=int, default=20261218)
    args = parser.parse_args()
    if not 0 <= args.moment_prior <= 1:
        parser.error("Moment prior mix must be a probability")
    if args.phase_context < 0:
        parser.error("Phase context must be nonnegative")
    run(args)


if __name__ == "__main__":
    main()
