"""Propagate checkpoint-derived Gaussian residual moments for SwiGLU channel ranking."""

import argparse
import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr

from .eval_data import wiki_segments
from .single_export import Student, clock, common_state, keep_only
from .single_probe import capture, dump, load

METHODS = ("norm", "local", "diagonal", "depth", "activation", "blend", "guarded")
TEXT_METHODS = ("activation", "blend", "guarded")


@dataclass
class Gaussian:
    mean: torch.Tensor
    covariance: torch.Tensor

    def scale(self, gain):
        return Gaussian(self.mean * gain, self.covariance * gain[:, None] * gain)

    def isotropic(self):
        eye = torch.eye(len(self.mean), device=self.mean.device, dtype=self.mean.dtype)
        return Gaussian(torch.zeros_like(self.mean), self.covariance.diagonal().mean() * eye)

    def rms(self, norm):
        scale = (self.mean.square().mean() + self.covariance.diagonal().mean() + norm.variance_epsilon)
        return norm.weight.float() * scale.rsqrt()


@dataclass
class SwiGLUMoments:
    mean: torch.Tensor
    second: torch.Tensor
    gate_gradient: torch.Tensor
    up_gradient: torch.Tensor
    explained_variance: torch.Tensor


def quadrature(device, dtype=torch.float32, order=24):
    nodes, weights = np.polynomial.hermite.hermgauss(order)
    return tuple(
        torch.as_tensor(x, device=device, dtype=dtype) for x in (np.sqrt(2) * nodes, weights / np.sqrt(np.pi))
    )


def swiglu_moments(gate, up, x, nodes, weights):
    """Integrate over the gate and analytically marginalize the linear up branch."""
    gate_c, up_c = gate @ x.covariance, up @ x.covariance
    gate_var = (gate_c * gate).sum(-1).clamp_min(0)
    up_var = (up_c * up).sum(-1).clamp_min(0)
    cross = (gate_c * up).sum(-1)
    gate_std = gate_var.clamp_min(1e-20).sqrt()
    gate_at_nodes = (gate @ x.mean)[:, None] + gate_std[:, None] * nodes
    up_along_gate = cross / gate_std
    up_mean = (up @ x.mean)[:, None] + up_along_gate[:, None] * nodes
    up_cond_var = (up_var - up_along_gate.square()).clamp_min(0)
    sigmoid = gate_at_nodes.sigmoid()
    silu = gate_at_nodes * sigmoid
    silu_grad = sigmoid + silu * (1 - sigmoid)
    eg = (silu_grad * up_mean) @ weights
    eu = silu @ weights
    explained = eg.square() * gate_var + eu.square() * up_var + 2 * eg * eu * cross
    return SwiGLUMoments(
        mean=(silu * up_mean) @ weights,
        second=(silu.square() * (up_mean.square() + up_cond_var[:, None])) @ weights,
        gate_gradient=eg,
        up_gradient=eu,
        explained_variance=explained,
    )


def embedding_gaussian(weights, chunk=8192):
    """First and second moments under equal mass on all embedding parameter rows."""
    dtype = torch.float32
    mean = weights.mean(0, dtype=dtype)
    scatter = torch.zeros((len(mean), len(mean)), dtype=dtype, device=mean.device)
    for part in weights.split(chunk):
        centered = part.float() - mean
        scatter.addmm_(centered.T, centered)
    return Gaussian(mean, scatter / len(weights))


def orient_embedding(statistics, orientation, seed):
    if orientation == "original":
        return statistics
    generator = torch.Generator(device="cpu").manual_seed(seed)
    signs = 2 * torch.randint(2, statistics.mean.shape, generator=generator) - 1
    return statistics.scale(signs.to(statistics.mean))


def add_attention(x, layer, post_norm, self_mass=0.25, other_tokens=8):
    """Close token mixing with a fixed self weight and independent context neighbors."""
    attn = layer.self_attn
    repeat = attn.num_key_value_groups
    if not post_norm:
        normalized = x.scale(x.rms(layer.input_layernorm))
    else:
        normalized = x
    value = attn.v_proj.weight.float()
    bias = attn.v_proj.bias
    value = value.reshape(-1, attn.head_dim, len(x.mean)).repeat_interleave(repeat, dim=0)
    output = attn.o_proj.weight.float()
    transform = output @ value.flatten(0, 1)
    mean = transform @ normalized.mean
    if bias is not None:
        mean = mean + output @ bias.float().reshape(-1, attn.head_dim).repeat_interleave(repeat, 0).flatten()
    if attn.o_proj.bias is not None:
        mean = mean + attn.o_proj.bias.float()
    mix_variance = self_mass**2 + (1 - self_mass) ** 2 / other_tokens
    covariance = mix_variance * ((transform @ normalized.covariance) @ transform.T)
    if post_norm:
        scale = Gaussian(mean, covariance).rms(layer.post_attention_layernorm)
        mean = mean * scale
        covariance = covariance * scale[:, None] * scale
        transform = transform * scale[:, None]
    else:
        transform = transform * x.rms(layer.input_layernorm)
    correlated = self_mass * (transform @ x.covariance)
    return Gaussian(x.mean + mean, x.covariance + covariance + correlated + correlated.T)


def ff_metric_and_residual(x, view, gate, up, down, moments, scale, norm=None):
    """Retain the linear Gaussian response and put remaining variance on the channel diagonal."""
    linear = moments.gate_gradient[:, None] * gate + moments.up_gradient[:, None] * up
    variance = (moments.second - moments.mean.square()).clamp_min(0)
    innovation = (variance - moments.explained_variance).clamp_min(0)
    output_mean = down @ moments.mean
    output_linear = down @ linear
    coupled = output_linear @ view.covariance
    output_cov = (coupled @ output_linear.T) + ((down * innovation) @ down.T)
    metric = down
    if norm is not None:
        rms = Gaussian(output_mean, output_cov).rms(norm)
        # Differentiate RMSNorm at the branch mean using its total expected energy.
        energy = output_mean.square().sum() + output_cov.diagonal().sum() + len(x.mean) * norm.variance_epsilon
        radial = output_mean / energy.clamp_min(1e-20)
        metric = rms[:, None] * (down - radial[:, None] * (output_mean @ down))
        output_mean = output_mean * rms
        output_cov = output_cov * rms[:, None] * rms
        output_linear = output_linear * rms[:, None]
    if scale is not None:
        output_linear = output_linear * scale
    cross = output_linear @ x.covariance
    covariance = x.covariance + output_cov + cross + cross.T
    return metric.square().sum(0), Gaussian(x.mean + output_mean, (covariance + covariance.T) / 2)


def hybrid_energy(text, prior, n):
    # Treat normalized weight scores as one pseudo-document.
    return (n * text / text.sum().clamp_min(1e-30) + prior / prior.sum().clamp_min(1e-30)) / (n + 1)


def squared_contribution(activations, down2):
    return activations.float().square().mean(0) * down2


def ordered_keep(score, width):
    return score.argsort(descending=True, stable=True)[:width].sort().values


def guarded_priority(observed, prior, width):
    """Reserve the highest 1% of the retained budget for the weight-only prior."""
    protected = prior.argsort(descending=True, stable=True)[:max(1, width // 100)]
    score = observed / observed.max().clamp_min(1e-30)
    score[protected] = 2 - torch.arange(len(protected), device=score.device) / len(protected)
    return score


def text_features(args, tokenizer, net, split, documents):
    if documents == 0:
        return {}, None
    raw = wiki_segments(
        tokenizer, split=split, count=documents, length=args.length, seed=args.seed, root=args.data
    )
    if split == "train":
        raw = [doc[:args.calibration_length] for doc in raw]
    ids = torch.tensor(raw, device=args.device, dtype=torch.long)
    digest = hashlib.sha256(np.asarray(raw, dtype="<i8").tobytes()).hexdigest()
    start = clock(args.device)
    feats = capture(net, list(range(len(net.model.layers))), ids, batch=documents)
    return feats, {"seconds": clock(args.device) - start, "batches": 1, "sha256": digest}


def mechanism(scores, support, hidden, down, metric, length):
    raw = hidden.to(down.device).float()
    prefix = raw[::length]
    body = raw.reshape(-1, length, raw.shape[-1])[:, 1:].flatten(0, 1)
    values = {}
    for label, sample in (("all", raw), ("prefix", prefix), ("body", body)):
        truth = squared_contribution(sample, metric)
        remainder = sample.clone()
        remainder[:, support] = 0
        error = remainder @ down.T
        full = sample @ down.T
        values[label] = {
            "channel_spearman": float(spearmanr(scores.cpu().numpy(), truth.cpu().numpy()).statistic),
            "kept_energy_fraction": float(truth[support].sum() / truth.sum().clamp_min(1e-30)),
            "pre_output_norm_relative_mse": float(error.square().sum() / full.square().sum().clamp_min(1e-30)),
        }
    return values


@torch.inference_mode()
def run(args):
    source = args.teacher
    if not any(method in TEXT_METHODS for method in args.methods):
        args.documents = 0
    if not 1 <= args.calibration_length <= args.length or args.documents < 0 or args.validation < 0:
        raise ValueError("Require nonnegative document counts and at least two positions per document")
    if any(method in TEXT_METHODS for method in args.methods) and args.documents == 0:
        raise ValueError("Activation-based controls require calibration documents")
    cfg = {
        "models": {"teacher": {"path": str(source)}},
        "sequence_length": args.length,
        "quadrature_order": 24,
        "attention_self_mass": args.attention_self_mass,
        "attention_independent_others": 8,
        "weight_prior_pseudo_documents": 1,
        "guarded_width_fraction": 0.01,
    }
    if args.embedding_orientation != "original":
        cfg["embedding_orientation"] = args.embedding_orientation
        cfg["embedding_orientation_seed"] = args.seed
    torch.cuda.set_device(args.device)
    net, tokenizer = load("teacher", cfg, args.device)
    if net.config.hidden_act != "silu" or not 0 < args.width < net.config.intermediate_size:
        raise ValueError("Require a strictly reduced SwiGLU FFN")
    if net.config.model_type not in ("qwen2", "llama", "olmo3"):
        raise ValueError("Unsupported residual-normalization layout")
    post_norm = net.config.model_type == "olmo3"
    students = {
        method: Student(
            f"{source.name}_{args.width}_{method}"
            + (f"{args.documents}" if method in TEXT_METHODS else ""),
            args.width,
            args.documents if method in TEXT_METHODS else 0,
        )
        for method in args.methods
    }
    nodes, weights = quadrature(args.device)
    torch.cuda.reset_peak_memory_stats(args.device)
    start = clock(args.device)
    residual = orient_embedding(embedding_gaussian(net.model.embed_tokens.weight), args.embedding_orientation, args.seed)
    planned = []
    for index, layer in enumerate(net.model.layers):
        attn_residual = add_attention(residual, layer, post_norm, self_mass=args.attention_self_mass)
        pre_scale = None if post_norm else attn_residual.rms(layer.post_attention_layernorm)
        ff_input = attn_residual if post_norm else attn_residual.scale(pre_scale)
        g, u, d = (proj.weight.float() for proj in (layer.mlp.gate_proj, layer.mlp.up_proj, layer.mlp.down_proj))
        moments = swiglu_moments(g, u, ff_input, nodes, weights)
        norm = layer.post_feedforward_layernorm if post_norm else None
        metric, residual = ff_metric_and_residual(attn_residual, ff_input, g, u, d, moments, pre_scale, norm)
        if not torch.isfinite(residual.covariance).all():
            raise FloatingPointError(f"Nonfinite residual covariance at layer {index}")
        # Keep local SiLU operating scale and norm gain, with only correlations and mean removed.
        isotropic = attn_residual.isotropic()
        if not post_norm:
            isotropic = isotropic.scale(pre_scale)
        diagonal = Gaussian(ff_input.mean, torch.diag(ff_input.covariance.diagonal()))
        scores = {
            "norm": g.square().sum(-1) + u.square().sum(-1) + d.square().sum(0),
            "local": swiglu_moments(g, u, isotropic, nodes, weights).second * metric,
            "diagonal": swiglu_moments(g, u, diagonal, nodes, weights).second * metric,
            "depth": moments.second * metric,
        }
        planned.append((scores, metric, float(ff_input.mean.norm()), float(ff_input.covariance.diagonal().mean())))
        print(f"weight moments layer {index + 1}/{len(net.model.layers)}", flush=True)
    construction = clock(args.device) - start
    peak = torch.cuda.max_memory_allocated(args.device)
    # Weight scores are complete before any corpus is opened.
    train, calibration = text_features(args, tokenizer, net, "train", args.documents)
    valid, validation = text_features(args, tokenizer, net, "validation", args.validation)
    rows = []
    for index, (layer, (scores, metric, mean_norm, avg_var)) in enumerate(zip(net.model.layers, planned, strict=True)):
        gate, up, down = (p.weight for p in (layer.mlp.gate_proj, layer.mlp.up_proj, layer.mlp.down_proj))
        if train:
            text = squared_contribution(train.pop(index).to(args.device), down.float().square().sum(0))
            scores["activation"] = text
            scores["blend"] = hybrid_energy(text, scores["depth"], args.documents)
            scores["guarded"] = guarded_priority(text, scores["depth"], args.width)
        diagnostics = {}
        hidden = valid.pop(index, None)
        for method, student in students.items():
            begin = clock(args.device)
            keep = ordered_keep(scores[method], args.width)
            student.add(index, keep_only(gate, up, down, keep), {"keep": keep.tolist()}, begin)
            if hidden is not None:
                diagnostics[method] = mechanism(
                    scores[method], keep, hidden, down.float(), metric, args.length
                )
        rows.append({"layer": index + 1, "mean_norm": mean_norm, "average_variance": avg_var, "validation": diagnostics})
    common = common_state(net)
    exports = [
        student.save(
            args.output, common,
            {**cfg, "sequence_length": args.calibration_length, "method": method}, source,
            calibration if student.budget else None,
        )
        for method, student in students.items()
    ]
    dump(
        args.report,
        {
            "teacher": str(source),
            "configuration": cfg,
            "device": torch.cuda.get_device_name(args.device),
            "weight_construction_seconds": construction,
            "weight_peak_allocated_bytes": peak,
            "validation": validation,
            "exports": exports,
            "layers": rows,
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher", type=Path, required=True)
    parser.add_argument("--width", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--device", default="cuda:1")
    parser.add_argument("--methods", choices=METHODS, nargs="+", default=list(METHODS))
    parser.add_argument("--data", type=Path, default=Path("data/eval"))
    parser.add_argument("--documents", type=int, default=1)
    parser.add_argument("--validation", type=int, default=4)
    parser.add_argument("--length", type=int, default=512)
    parser.add_argument("--calibration-length", type=int)
    parser.add_argument("--seed", type=int, default=20261217)
    parser.add_argument("--attention-self-mass", type=float, default=0.25)
    parser.add_argument("--embedding-orientation", choices=("original", "flip"), default="original")
    args = parser.parse_args()
    if args.calibration_length is None:
        args.calibration_length = args.length
    if args.length < 2:
        parser.error("Need at least two positions per diagnostic document")
    if not 0 <= args.attention_self_mass <= 1:
        parser.error("Attention self mass must be a probability")
    run(args)


if __name__ == "__main__":
    main()
