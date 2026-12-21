"""Measure the frozen cross6 linearized context-output operator from weights alone."""

import argparse
import math
from pathlib import Path

import torch
from query_layered_frontier import attention_moments, norm_map, policy
from query_stein_softmax import rotation, save_rows
from safetensors import safe_open

from drydistill.single_probe import load
from drydistill.weight_moments import Gaussian


def expected_denominator(weight, x, diagonal):
    variance = ((weight @ x.covariance) * weight).sum()
    second = variance + (weight @ x.mean).square().sum()
    if diagonal is not None:
        second += (diagonal.square() * (x.covariance.diag() + x.mean.square())).sum()
    return (second.clamp_min(0) / len(x.mean) + 1e-6).sqrt()


def heads(block, x, archive, layer, name, shape):
    prefix = f"model.layers.{layer}.self_attn.{name}"
    original = getattr(block.self_attn, f"{name}_proj").weight.float()
    gain = getattr(block.self_attn, f"{name}_norm").weight.float()
    matrix = archive.get_tensor(prefix + "_proj.weight").to(device=original.device, dtype=original.dtype)
    retained = archive.get_tensor(prefix + "_norm.weight").to(device=original.device, dtype=original.dtype)
    teacher = original * gain[:, None] / expected_denominator(original, x, None)
    student = original * retained[:, None] / expected_denominator(matrix[:-1], x, matrix[-1])
    return teacher.view(shape), student.view(shape)


def rnorm(tensor):
    return tensor.square().mean().sqrt()


def covariance_probes(covariance, n, rng):
    rms = covariance.diag().mean()
    eye = torch.eye(len(covariance), device=covariance.device)
    symmetric = (covariance + covariance.T) * 0.5
    for fraction in (1e-6, 1e-5, 1e-4, 1e-3):
        factor, error = torch.linalg.cholesky_ex(symmetric + (fraction * rms) * eye)
        if not error:
            probe = torch.randn((n, len(covariance)), device=covariance.device, generator=rng)
            return probe @ factor.T, fraction
    raise ValueError("Gaussian covariance could not be factored for a weight-only probe")


@torch.inference_mode()
def run(args):
    model, _ = load("teacher", {"models": {"teacher": {"path": str(args.teacher)}}}, args.device)
    device = model.model.embed_tokens.weight.device
    phases = policy(model.config, 2048, device)
    rows = []
    with safe_open(args.student / "model.safetensors", framework="pt", device="cpu") as archive:
        for layer in args.layers:
            i = layer - 1
            block = model.model.layers[i]
            attn = block.self_attn
            local = attn.sliding_window
            phase, multiplier = phases[i]
            freq = phase / (min(2048, local) if local else 2048)
            x = Gaussian(**torch.load(args.moments / f"layer_{layer:02d}.pt", map_location=device, weights_only=True))
            y, _, _ = attention_moments(x, block, args.self_mass)
            transform = attn.o_proj.weight.float().reshape(model.config.hidden_size, model.config.num_attention_heads, -1)
            values = attn.v_proj.weight.float().view(model.config.num_attention_heads, attn.head_dim, -1)
            residual = y.mean - x.mean
            raw_mean = transform.flatten(1) @ (values.flatten(0, 1) @ x.mean)
            raw_cov = (transform.flatten(1) @ values.flatten(0, 1))
            raw_cov = ((raw_cov @ x.covariance) @ raw_cov.T) * (args.self_mass**2 + (1 - args.self_mass)**2 / 8)
            tangent = norm_map(raw_mean, raw_cov, block.post_attention_layernorm)
            shape = values.shape
            q0, q1 = heads(block, x, archive, i, "q", shape)
            k0, k1 = heads(block, x, archive, i, "k", shape)
            rng = torch.Generator(device=device).manual_seed(20261218 + layer)
            probes, jitter = covariance_probes(x.covariance, args.probes, rng)
            self_value = args.self_mass * ((probes @ values.mT).transpose(0, 1).flatten(1) @ transform.flatten(1).T)
            context_values = []
            for query, key in ((q0, k0), (q1, k1)):
                q = (probes @ query.mT) * (multiplier**2 / math.sqrt(attn.head_dim))
                vck = (values @ x.covariance) @ key.mT
                context_values.append((q, vck))
            for length in (32, 128, 512, 2048, 8192):
                history = min(length, local or length) - 1
                lag = torch.arange(1, history + 1, dtype=torch.float32, device=device)
                theta = lag[:, None] * freq[None, :]
                cosine, sine = theta.cos().mean(0), theta.sin().mean(0)
                output = []
                for q, vck in context_values:
                    mean = rotation(q, cosine, sine)
                    response = (mean @ vck.mT).transpose(0, 1).flatten(1) @ transform.flatten(1).T
                    no_phase = (q @ vck.mT).transpose(0, 1).flatten(1) @ transform.flatten(1).T
                    output.append(((1 - args.self_mass) * response, (1 - args.self_mass) * no_phase))
                ref, ref_no_phase = output[0]
                student, student_no_phase = output[1]
                delta = ref - student
                base = ref + self_value
                rows.append({
                    "layer": layer, "window": length, "context_keys": len(lag), "probes": args.probes,
                    "cholesky_jitter": jitter, "teacher_attention_rms": rnorm(base).item(),
                    "delta_rms": rnorm(delta).item(), "delta_post_rms": rnorm(delta @ tangent.T).item(),
                    "delta_fraction_of_teacher": (rnorm(delta) / rnorm(base).clamp_min(1e-30)).item(),
                    "delta_post_fraction_of_teacher": (
                        rnorm(delta @ tangent.T) / rnorm(base @ tangent.T).clamp_min(1e-30)
                    ).item(),
                    "phase_retention_delta": (rnorm(delta) / rnorm(ref_no_phase - student_no_phase).clamp_min(1e-30)).item(),
                    "phase_retention_context": (rnorm(ref) / rnorm(ref_no_phase).clamp_min(1e-30)).item(),
                    "predicted_branch_mean_rms": rnorm(residual).item(),
                })
    args.output.mkdir(parents=True, exist_ok=True)
    save_rows(args.output / "weight_operator_scale.csv", rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher", type=Path, default=Path("data/models/olmo-base"))
    parser.add_argument("--student", type=Path, default=Path("/tmp/dry_disutil_20261218/query_layered_frontier/cross6"))
    parser.add_argument("--moments", type=Path, default=Path("results/query_stein_softmax/moments"))
    parser.add_argument("--output", type=Path, default=Path("results/query_stein_softmax"))
    parser.add_argument("--layers", type=int, nargs="+", default=[1, 8, 16, 29, 32])
    parser.add_argument("--probes", type=int, default=64)
    parser.add_argument("--self-mass", type=float, default=0.25)
    parser.add_argument("--device", default="cuda")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
