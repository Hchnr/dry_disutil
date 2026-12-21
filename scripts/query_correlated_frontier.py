"""Allocate an exact Q/K budget using cross-plane RoPE logit interactions."""

import argparse
import json
from copy import deepcopy
from pathlib import Path

import torch
from query_layered_frontier import policy, write_student
from query_plane_frontier import BASE_GAIN, output_factors, projection_names
from transformers import AutoConfig

from drydistill.query_compact import PROJECTION_CONFIGS, query_weights, read_weights
from drydistill.rope_plane_selection import allocate_quadratic, plane_gram
from drydistill.rope_repair import PhaseMoments
from drydistill.single_export import file_hash
from drydistill.single_probe import dump


def phase_tables(angles, length, window):
    span = min(length, window or length)
    frequencies = angles.double() / span
    phases = PhaseMoments.causal(frequencies, length, window)
    lags = torch.arange(span, device=angles.device, dtype=torch.double)
    mass = (length - lags) / (length - lags).sum()
    phi = lags[:, None] * frequencies
    cosine, sine = mass @ phi.cos(), mass @ phi.sin()
    return phases, (cosine.repeat(2), torch.cat((sine, -sine)))


def layer_matrices(weights, gains, mean, covariance, context, heads, eps, scale):
    width = weights[0].shape[0] // heads
    mean = mean.double()
    cov = covariance.double()
    cov = (cov + cov.T) / 2
    second = cov + mean[:, None] * mean[None, :]
    # Anchor the second moment while keeping the original scale and an explicit
    # distinction between phase-varying means and key variance.
    diagonal_prior = second.diagonal().mean() * 0.5
    mean = mean * 0.5 ** 0.5
    cov *= 0.5
    cov.diagonal().add_(diagonal_prior)
    second = cov + mean[:, None] * mean[None, :]
    effective, contribution = [], []
    for weight, gain in zip(weights, gains, strict=True):
        den = ((weight.double() @ second * weight.double()).sum(-1)).clamp_min(0)
        rows = (weight.double() * (gain.double() / (den.mean() + eps).sqrt())[:, None]).reshape(heads, width, -1)
        effective.append(rows)
        contribution.append(den.view(heads, width) / den.sum().clamp_min(1e-30))
    q, k = effective
    query_gram = (q @ second) @ q.mT
    key_gram = (k @ cov) @ k.mT
    key_mean = k @ mean
    qkeep, kkeep = [(g.abs() >= BASE_GAIN).view(heads, width) for g in gains]
    full = torch.ones_like(qkeep)
    phases, mean_phase = context
    def bilinear(left, right):
        return plane_gram(query_gram, key_gram, key_mean, phases, mean_phase, *left, *right)

    teacher = bilinear((full, full), (full, full)).sum((-1, -2)).clamp_min(0) * scale
    gram = bilinear((qkeep, kkeep), (qkeep, kkeep)) * scale
    gram = (gram + gram.mT) / 2
    cross = bilinear((qkeep, kkeep), (full, full)) * scale
    bias = (cross - gram).sum(-1)
    keep = torch.stack((qkeep, kkeep), dim=1).reshape(heads, 2, 2, width//2)
    energy = torch.stack(contribution, dim=1).reshape_as(keep) * keep
    guard = 0.5 * teacher.sum() * energy.sum(dim=2).square().sum(dim=1)
    initial_error = (teacher - 2 * cross.sum((-1, -2)) + gram.sum((-1,-2))).clamp_min(0)
    return keep, gram, bias, teacher, guard, initial_error


def build_output(args, state, config, evidence, method):
    keep, gram, bias, teacher, guard, initial, factors, moment_hashes = evidence
    _, heads, _, _, planes = keep.shape
    rank = 9
    rows = args.net_rows + rank * 2 * len(keep) - int((~keep).sum())
    if rows < 0 or ((~keep).sum(dim=(1, 3, 4)) <= rank).any():
        raise ValueError("The required low-gain mask already exceeds the budget")
    cost, live = keep.sum(dim=(2, 3)), keep.any(dim=3).all(dim=2)
    weight = factors.clone()
    if method == "risk":
        relative_error_scale = (teacher.mean(dim=1, keepdim=True) / teacher.clamp_min(1e-20)).sqrt()
        weight = weight * relative_error_scale.clamp(0.25, 4)
    if method == "diagonal":
        objective = torch.diag_embed(gram.diagonal(dim1=-2, dim2=-1))
        linear = torch.zeros_like(bias)
    else:
        objective, linear = gram, bias
    objective = (objective + torch.diag_embed(guard)) * weight[:, :, None, None]
    linear = linear * weight[:, :, None]
    chosen = allocate_quadratic(objective.reshape(-1, planes, planes).numpy(), linear.reshape(-1, planes).numpy(),
                                cost.reshape(-1, planes).numpy(), live.reshape(-1, planes).numpy(), rows)
    selected = torch.from_numpy(chosen.reshape(-1, heads, planes))
    vector = selected.to(gram.dtype)
    without_cross = (vector * gram.diagonal(dim1=-2, dim2=-1)).sum()
    complete = (initial + 2*(bias * vector).sum(-1) + torch.einsum("lhp,lhpq,lhq->lh", vector, gram, vector)).sum()
    remove = ~keep | selected[:, :, None, None, :]
    metadata = deepcopy(config)
    live_state = state.copy()
    for field in PROJECTION_CONFIGS.values():
        metadata[field] = []
    for layer, names in enumerate(projection_names(len(keep))):
        for proj, (role, name) in enumerate(zip(PROJECTION_CONFIGS, names, strict=True)):
            wkey, gkey = name + "_proj.weight", name + "_norm.weight"
            weights, gains = (state[key].to(args.device) for key in (wkey, gkey))
            mask = remove[layer, :, proj].flatten().to(args.device)
            w, g, ids = query_weights(weights, gains, mask, rank, args.seed+layer, diagonal=True)
            live_state[wkey], live_state[gkey] = w.cpu().contiguous(), g.cpu().contiguous()
            metadata[PROJECTION_CONFIGS[role]].append({"keep": ids.tolist(), "rank": rank, "diagonal": True})
    total = sum(p.numel() for p in state.values())
    count = sum(p.numel() for p in live_state.values())
    if total-count != args.net_rows * config["hidden_size"]:
        raise ValueError("The export did not reach the physical parameter count")
    folder = args.output / method
    digest = write_student(live_state, metadata, args.teacher, folder)
    dump(folder / "mapping.json", {
        "source": str(args.teacher), "parameters": count, "teacher_parameters": total, "model_sha256": digest,
        "method": method, "net_qk_rows": args.net_rows, "rank": rank, "seed": args.seed, "phase_context": args.context,
        "calibration_tokens": 0, "forward_passes": 0, "backward_steps": 0, "moment_file_sha256": moment_hashes,
        "removed_planes": int(vector.sum()), "expected_initial_squared_logit_error": float(initial.sum()),
        "expected_complete_squared_logit_error_relative_to_teacher_energy": float(complete / teacher.sum()),
        "expected_independent_error_relative_to_teacher_energy": float(without_cross / teacher.sum()),
        "new_rows_per_layer": (cost * selected).sum(dim=(1, 2)).tolist(),
    })
    print("READY", method, count, float(complete / teacher.sum()), flush=True)


@torch.inference_mode()
def run(args):
    cfg = AutoConfig.from_pretrained(args.teacher, local_files_only=True)
    if cfg.model_type != "olmo3" or cfg.num_attention_heads != cfg.num_key_value_heads or cfg.attention_bias:
        raise ValueError("Expected a bias-free per-head OLMo 3 teacher")
    config = json.loads((args.teacher / "config.json").read_text())
    if len(set(args.methods)) != len(args.methods) or any(
        (args.output / name).resolve() == args.teacher.resolve() for name in args.methods
    ):
        raise ValueError("Use distinct destinations and preserve the teacher")
    state = read_weights(args.teacher)
    moments = {}
    records, hashes = [], {}
    heads = cfg.num_attention_heads
    width = getattr(cfg, "head_dim", None) or cfg.hidden_size // heads
    factor = output_factors(state, cfg.num_hidden_layers, heads, width, args.device)
    phases = policy(cfg, args.context, args.device)
    for layer, names in enumerate(projection_names(cfg.num_hidden_layers)):
        moment_file = args.moments / f"layer_{layer+1:02}.pt"
        stats = torch.load(moment_file, map_location=args.device, weights_only=True)
        hashes[moment_file.name] = file_hash(moment_file)
        weights = [state[p + "_proj.weight"].to(args.device) for p in names]
        gains = [state[p + "_norm.weight"].to(args.device) for p in names]
        label = cfg.layer_types[layer]
        angles, amplitude = phases[layer]
        if label not in moments:
            window = cfg.sliding_window if label == "sliding_attention" else None
            moments[label] = phase_tables(angles, args.context, window)
        values = layer_matrices(weights, gains, stats["mean"], stats["covariance"], moments[label], heads,
                                cfg.rms_norm_eps, amplitude**4 / width)
        records.append(tuple(t.cpu() for t in values))
    evidence = tuple(torch.stack(xs) for xs in zip(*records, strict=True)) + (factor, hashes)
    print("Analytic covariance complete", flush=True)
    for method in args.methods:
        build_output(args, state, config, evidence, method)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher", type=Path, default=Path("data/models/olmo-base"))
    parser.add_argument("--moments", type=Path, default=Path("results/query_stein_softmax/moments"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--methods", choices=("diagonal", "joint", "risk"), default=("diagonal", "joint", "risk"), nargs="+")
    parser.add_argument("--net-rows", type=int, default=106905)
    parser.add_argument("--context", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=20261218)
    parser.add_argument("--device", default="cuda:2")
    run(parser.parse_args())
