"""Closed-form FFN reconstruction using only the weights' propagated moments."""

import argparse
import json
from pathlib import Path

import torch

from .factor_repair import validate_mapping
from .single_export import Student, clock, common_state, file_hash
from .single_probe import dump, load, projections
from .weight_moments import (
    Gaussian,
    SwiGLUMoments,
    add_attention,
    embedding_gaussian,
    ff_metric_and_residual,
    orient_embedding,
    quadrature,
    swiglu_moments,
)


def ridge_from_features(features, innovation, down, keep, relative_ridge):
    """Regress the deleted output on retained channels under a Gaussian closure.

    The surrogate uncentered Gram is Phi Phi^T + diag(innovation). Off-diagonal
    moments of the nonlinear innovations are dropped. The linear and mean
    coordinates of Phi remain shared between the removed and retained groups.
    """
    mask = torch.ones(len(features), dtype=torch.bool, device=features.device)
    mask[keep] = False
    retained = features[keep]
    removed = features[mask]
    dk = down[:, keep].double()
    dr = down[:, mask].double()
    innovation = innovation.double().clamp_min(0)
    if not len(removed):
        return down[:, keep].contiguous(), {"predicted_relative_error": 0.0, "relative_step": 0.0}
    fs2 = features.square().sum(dim=1)
    lam = relative_ridge * (fs2[keep] + innovation[keep]).mean().clamp_min(1e-24)
    inv_diagonal_root = (innovation[keep] + lam).rsqrt()
    basis = retained * inv_diagonal_root[:, None]
    system = basis.T @ basis
    system.diagonal().add_(1)
    target = removed.T @ dr.T
    coeff = torch.cholesky_solve(target, torch.linalg.cholesky(system))
    update = (basis @ coeff) * inv_diagonal_root[:, None]
    remaining = target - retained.T @ update
    historical_noise = (dr.square() @ innovation[mask]).sum()
    before = target.square().sum() + historical_noise
    after = remaining.square().sum() + historical_noise + (update.square().T @ innovation[keep]).sum()
    return (dk + update.T).to(dtype=down.dtype).contiguous(), {
        "predicted_relative_error": float(after / before.clamp_min(1e-24)),
        "relative_step": float(update.norm() / dk.norm().clamp_min(1e-24)),
        "linear_drop_share": float(target.square().sum() / before.clamp_min(1e-24)),
    }


def moment_coordinates(g, u, dist, moments):
    """Gaussian linear projection from Stein's identity, plus a constant coordinate."""
    cov = dist.covariance.double()
    cov = (cov + cov.T) * 0.5
    jitter = cov.diagonal().abs().mean().clamp_min(1e-20) * 1e-10
    for _ in range(5):
        candidate = cov.clone()
        candidate.diagonal().add_(jitter)
        factor, status = torch.linalg.cholesky_ex(candidate)
        if status.item() == 0:
            break
        jitter = jitter * 100
    else:
        raise FloatingPointError("Unable to factor propagated covariance without changing its magnitude")
    jacobian = (
        moments.gate_gradient.double()[:, None] * g.double()
        + moments.up_gradient.double()[:, None] * u.double()
    )
    phi = torch.cat((moments.mean.double()[:, None], jacobian @ factor), dim=1)
    innovation = (moments.second.double() - phi.square().sum(1)).clamp_min(0)
    return phi, innovation, float(jitter)


def slice_moments(moments, keep):
    return SwiGLUMoments(
        mean=moments.mean[keep],
        second=moments.second[keep],
        gate_gradient=moments.gate_gradient[keep],
        up_gradient=moments.up_gradient[keep],
        explained_variance=moments.explained_variance[keep],
    )


@torch.inference_mode()
def run(args):
    if (
        args.ridge <= 0
        or not 0 < args.strength <= 1
        or args.self_mass is not None
        and not 0 <= args.self_mass <= 1
    ):
        raise ValueError("Expected positive ridge, strength in (0,1], and optional attention mass in [0,1]")
    torch.cuda.set_device(args.device)
    manifest = json.loads((args.source / "mapping.json").read_text())
    if manifest["calibration_tokens"] != 0 or manifest["forward_passes"] != 0:
        raise ValueError("The source mask must itself use no calibration")
    manifest["factor_calibration_tokenizer"] = file_hash(args.source / "tokenizer.json")
    cfg = manifest["config"]
    cfg["models"]["teacher"] = {"path": str(args.teacher)}
    net, _ = load("teacher", cfg, args.device)
    slots, widths = validate_mapping(
        net, manifest, args.teacher / "tokenizer.json", args.teacher / "source.json"
    )
    if len(set(widths)) != 1:
        raise ValueError("This experiment uses one common width")
    post_norm = net.config.model_type == "olmo3"
    nodes, weights = quadrature(args.device, order=cfg.get("quadrature_order", 24))
    common = common_state(net)
    start = clock(args.device)
    root = orient_embedding(
        embedding_gaussian(net.model.embed_tokens.weight),
        cfg.get("embedding_orientation", "original"),
        cfg.get("embedding_orientation_seed", 20261217),
    )
    name = f"{args.source.name}_{args.mode}_r{args.ridge:g}_s{args.strength:g}"
    if args.self_mass is not None:
        name += f"_mass{args.self_mass:g}"
    model = Student(name, widths[0], 0)
    residual = Gaussian(root.mean, root.covariance)
    rows = []
    for i, layer in enumerate(net.model.layers):
        t = clock(args.device)
        keep = torch.tensor(slots[str(i)]["keep"], device=args.device)
        g, u, d, _ = projections(layer, not post_norm)
        step = add_attention(
            residual,
            layer,
            post_norm,
            self_mass=cfg.get("attention_self_mass", 0.25) if args.self_mass is None else args.self_mass,
            other_tokens=cfg.get("attention_independent_others", 8),
        )
        prescale = None if post_norm else step.rms(layer.post_attention_layernorm)
        ff_input = step if post_norm else step.scale(prescale)
        gate, up, down = g.float(), u.float(), d.float()
        moments = swiglu_moments(gate, up, ff_input, nodes, weights)
        phi, innovation, jitter = moment_coordinates(gate, up, ff_input, moments)
        fitted, stats = ridge_from_features(phi, innovation, d, keep, args.ridge)
        original = d[:, keep]
        stored = torch.lerp(original.float(), fitted.float(), args.strength).to(d.dtype)
        stats.update(covariance_jitter=jitter)
        model.add(i, (g[keep], u[keep], stored), {"keep": keep.tolist(), **stats}, t)
        norm = layer.post_feedforward_layernorm if post_norm else None
        if args.mode == "dense":
            _, residual = ff_metric_and_residual(step, ff_input, gate, up, down, moments, prescale, norm)
        else:
            _, residual = ff_metric_and_residual(
                step,
                ff_input,
                gate[keep],
                up[keep],
                stored.float(),
                slice_moments(moments, keep),
                prescale,
                norm,
            )
        if not torch.isfinite(residual.covariance).all():
            raise FloatingPointError(f"Nonfinite covariance at layer {i + 1}")
        rows.append({"layer": i + 1, **stats})
        print(name, i + 1, "/", len(net.model.layers), flush=True)
    config = {
        **cfg,
        "moment_repair": {
            "mapping": str(args.source),
            "mapping_sha256": file_hash(args.source / "mapping.json"),
            "mode": args.mode,
            "weight_only": True,
            "ridge": args.ridge,
            "strength": args.strength,
            "self_mass_override": args.self_mass,
            "innovation": "independent residual after Gaussian linear projection",
        },
    }
    record = model.save(args.output, common, config, args.teacher)
    dump(
        args.results / (name + ".json"),
        {
            "checkpoint": record,
            "layers": rows,
            "wall_seconds": clock(args.device) - start,
            "peak_gpu_bytes": torch.cuda.max_memory_allocated(args.device),
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--mode", choices=("dense", "rollout"), default="dense")
    parser.add_argument("--ridge", type=float, default=0.1)
    parser.add_argument("--strength", type=float, default=1.0)
    parser.add_argument("--self-mass", type=float)
    parser.add_argument("--device", default="cuda:4")
    parser.add_argument("--output", type=Path, default=Path("artifacts/moment_repair"))
    parser.add_argument("--results", type=Path, default=Path("results/moment_repair"))
    run(parser.parse_args())
