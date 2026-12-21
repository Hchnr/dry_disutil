"""Measure two same-base teachers' update subspaces and diagnose BF16 merging."""

import argparse
import csv
import math
import re
import sys
import time
from pathlib import Path

import torch
from torch import Tensor

from .fusion_export import Weights, _serialize, check_sources, finalize, groups, write_json

PROJECTION = re.compile(r"^model\.layers\.(\d+)\.(self_attn|mlp)\.(\w+_proj)\.weight$")


def overlap(a: Tensor, b: Tensor) -> tuple[Tensor, Tensor]:
    """Overlap of two equal-rank orthonormal bases and its exact sign-flip expectation."""
    rank = a.shape[1]
    actual = (a.T @ b).square().sum() / rank
    conditional_null = ((a.square().sum(1)) * (b.square().sum(1))).sum() / rank
    return actual, conditional_null


def ridge_correction(a: Tensor, b: Tensor, va: Tensor, vb: Tensor, ridge: float):
    """Return left and right factors of a ridge correction around the equal-weight merge."""
    x = torch.cat((va, vb), dim=1)
    residual = (a - b) @ x * 0.5
    residual[:, va.shape[1] :] *= -1
    gram = x.T @ x
    gram.diagonal().add_(ridge)
    left = torch.linalg.solve(gram, residual.T).T
    return left, x


def frobenius_sq(x):
    return x.square().sum()


def summarize_geometry(a, b, sa, sb, energy_a, energy_b, u, v, rank):
    ua, ub = [x[:, :rank] for x in u]
    va, vb = [x[:, :rank] for x in v]
    left, left_null = overlap(ua, ub)
    right, right_null = overlap(va, vb)
    dots = (ua.T @ ub) * (va.T @ vb)
    coeff = sa[:rank, None] * sb[:rank]
    leading_cos = (dots * coeff).sum() / (sa[:rank].norm() * sb[:rank].norm()).clamp_min(1e-20)
    a_on_a, b_on_a = a @ va, b @ va
    a_on_b, b_on_b = a @ vb, b @ vb
    return {
        "rank": rank,
        "left_overlap": left.item(),
        "left_uniform_null": rank / ua.shape[0],
        "left_sign_null": left_null.item(),
        "right_overlap": right.item(),
        "right_uniform_null": rank / va.shape[0],
        "right_sign_null": right_null.item(),
        "leading_delta_a_energy": (sa[:rank].square().sum() / energy_a).item(),
        "leading_delta_b_energy": (sb[:rank].square().sum() / energy_b).item(),
        "leading_delta_cosine": leading_cos.item(),
        "b_on_a_energy_ratio": (frobenius_sq(b_on_a) / frobenius_sq(a_on_a)).item(),
        "a_on_b_energy_ratio": (frobenius_sq(a_on_b) / frobenius_sq(b_on_b)).item(),
        "b_on_a_cosine": cosine(a_on_a, b_on_a).item(),
        "a_on_b_cosine": cosine(a_on_b, b_on_b).item(),
    }


def cosine(a, b):
    return (a * b).sum() / (a.norm() * b.norm()).clamp_min(1e-20)


def bf16_mix_geometry(base, a, b):
    """Measure representability of the mean when exactly one teacher changes a coordinate."""
    math_only = (a != 0) & (b == 0)
    code_only = (b != 0) & (a == 0)
    single = math_only | code_only
    mean_delta = (a + b) * 0.5
    actual_delta = round_update(base, mean_delta)
    total = single.sum().item()
    erased = ((actual_delta == 0) & single).sum().item()
    first_order_energy = (mean_delta.square() * single).sum().item()
    erasure_energy = (mean_delta.square() * ((actual_delta == 0) & single)).sum().item()
    keep_energy = (actual_delta.square() * single).sum().item()
    return {
        "math_only_coordinates": math_only.sum().item(),
        "code_only_coordinates": code_only.sum().item(),
        "both_coordinates": ((a != 0) & (b != 0)).sum().item(),
        "erased_when_one_expert_changed": erased,
        "single_expert_erasure_rate": erased / total if total else 0.0,
        "single_expert_mean_energy": first_order_energy,
        "single_expert_erased_mean_energy": erasure_energy,
        "single_expert_rounded_mean_energy": keep_energy,
    }


def round_update(base, delta):
    reference = base.float()
    return (reference + delta).to(base.dtype).float() - reference


def nearby_values(target, dtype):
    nearest = target.to(dtype)
    low = nearest.float()
    direction = torch.where(target > low, torch.inf, -torch.inf).to(dtype)
    other = torch.nextafter(nearest, direction).float()
    step = torch.where((target != low) & other.isfinite(), other - low, 0)
    return low, step


def stochastic_round(target: Tensor, dtype: torch.dtype, generator: torch.Generator):
    nearest, step = nearby_values(target, dtype)
    probability = torch.where(step == 0, 0.0, (target - nearest) / step)
    choose_other = torch.rand(target.shape, device=target.device, generator=generator) < probability
    return (nearest + choose_other * step).to(dtype)


def subspace_round(
    target: Tensor, basis: Tensor, dtype: torch.dtype, penalty=0.02, block=64, sweeps=2, ties_only=False
):
    """Choose adjacent representable values to reduce projected rounding residuals.

    Each row and each block chooses a single beneficial coordinate flip for
    ||(Q - target) basis||² + penalty * ||Q - target||². Blocks are applied in
    order so a simultaneous update cannot hide interference between flips.
    """
    lo, step = nearby_values(target, dtype)
    if ties_only:
        # Both neighbors minimize entrywise MSE at the exact FP32 midpoint.
        step = step.masked_fill((target - lo) * 2 != step, 0)
    residual = (lo - target) @ basis
    initial_obj = frobenius_sq(residual) + penalty * frobenius_sq(lo - target)
    quantized = lo.clone()
    flipped = torch.zeros_like(target, dtype=torch.bool)
    gain_scale = basis.square().sum(dim=1) + penalty
    rows = torch.arange(len(target), device=target.device)
    ncols = target.shape[1]
    for sweep in range(sweeps):
        starts = range(0, ncols, block)
        if sweep % 2:
            starts = reversed(starts)
        for start in starts:
            stop = min(start + block, ncols)
            part = slice(start, stop)
            local = basis[part]
            delta = torch.where(flipped[:, part], -step[:, part], step[:, part])
            grads = residual @ local.T + penalty * (quantized[:, part] - target[:, part])
            increase = 2 * delta * grads + delta.square() * gain_scale[part]
            value, column = increase.min(dim=1)
            column += start
            active = value < 0
            change = delta[rows, column - start] * active
            quantized[rows, column] += change
            residual.add_(basis[column] * change[:, None])
            flipped[rows, column] ^= active
    out = quantized.to(dtype)
    error = out.float() - target
    end_obj = frobenius_sq(error @ basis) + penalty * frobenius_sq(error)
    return out, float(initial_obj), float(end_obj)


def spectral_ridge(a, b, bases, rank, ridge):
    va, vb = (q[:, :rank] for q in bases)
    left, basis = ridge_correction(a, b, va, vb, ridge)
    return 0.5 * (a + b) + left @ basis.T, basis


def fit_diagnostics(base, a, b, u, s, v, rank, ridge):
    """Evaluate construction directions and the immediately following, unused singular directions."""
    va, vb = (q[:, :rank] for q in v)
    heldout_a, heldout_b = (q[:, rank : 2 * rank] for q in v)
    eval_basis = torch.cat((va, vb, heldout_a, heldout_b), dim=1)
    a_out, b_out = a @ eval_basis, b @ eval_basis
    sum_out = a_out + b_out
    left, x = ridge_correction(a, b, va, vb, ridge)
    low_rank_out = sum(
        (ui[:, :rank] * si[:rank]) @ (vi[:, :rank].T @ eval_basis) for ui, si, vi in zip(u, s, v, strict=True)
    )
    avg = 0.5 * (a + b)
    patch = left @ x.T
    # Two-expert form of Joint Null-Space Projection without changing the
    # common bias terms or model architecture.
    jnsp = (a @ vb) @ (vb.T @ eval_basis) + (b @ va) @ (va.T @ eval_basis)
    out = {
        "mean": sum_out * 0.5,
        "task_add": sum_out,
        "jnsp": sum_out - jnsp,
        "mean_plus_half_top_sum": (sum_out + low_rank_out) * 0.5,
        "ridge": sum_out * 0.5 + left @ (x.T @ eval_basis),
        "export_mean": round_update(base, avg) @ eval_basis,
        "export_task_add": round_update(base, a + b) @ eval_basis,
        "export_ridge": round_update(base, avg + patch) @ eval_basis,
    }
    ref = (a_out, b_out, a_out, b_out)
    metrics = {"ridge_displacement_over_mean": (patch.norm() / avg.norm().clamp_min(1e-20)).item()}
    for name, result in out.items():
        for chunk, teacher, index in (
            ("fit", "math", 0),
            ("fit", "code", 1),
            ("next", "math", 2),
            ("next", "code", 3),
        ):
            sel = slice(index * rank, (index + 1) * rank)
            error = frobenius_sq(result[:, sel] - ref[index][:, sel])
            metrics[f"{name}_{chunk}_{teacher}"] = (error / frobenius_sq(ref[index][:, sel])).item()
    return metrics


def new_export(folder, method, args, sources):
    cfg = {"results": args.output}
    folder.mkdir(parents=True)
    record = {
        "method": method,
        "sources": sources,
        "settings": {
            "rank": args.rank,
            "ridge": args.ridge,
            "round_penalty": args.round_penalty,
            "round_block": args.round_block,
            "round_sweeps": args.round_sweeps,
            "round_ties_only": args.round_ties_only,
        },
        "sample_tokens": 0,
        "sample_forward_passes": 0,
        "gradient_steps": 0,
        "argv": sys.argv,
        "torch_version": str(torch.__version__),
        "device": str(args.device),
        "index": {"weight_map": {}, "metadata": {"total_size": 0, "total_parameters": 0}},
        "shards": {},
        "layers": [],
    }
    return cfg, record


def compare_rounding(base, a, b, v, rank, args, export, generator):
    reference = base.float()
    ridge, basis = spectral_ridge(a, b, v, rank, args.ridge)
    candidates = {"delta-round-mean": 0.5 * (a + b), "delta-round-ridge": ridge}
    metrics, weights = {}, {}
    heldout = torch.cat([q[:, rank : 2 * rank] for q in v], dim=1)
    for method, delta in candidates.items():
        target = reference + delta
        rounded, before, after = subspace_round(
            target,
            basis,
            base.dtype,
            args.round_penalty,
            args.round_block,
            args.round_sweeps,
            args.round_ties_only,
        )
        metrics[f"{method}_objective_before"] = before
        metrics[f"{method}_objective_after"] = after
        random = stochastic_round(target, base.dtype, generator)
        for label, value in (("nearest", target.to(base.dtype)), ("aware", rounded), ("stochastic", random)):
            delta_error = value.float() - target
            metrics[f"{method}_{label}_next_error"] = frobenius_sq(delta_error @ heldout).item()
            metrics[f"{method}_{label}_frobenius_error"] = frobenius_sq(delta_error).item()
            if label == "stochastic":
                proc_error = frobenius_sq(delta_error @ basis).item()
                metrics[f"{method}_objective_stochastic"] = (
                    proc_error + args.round_penalty * metrics[f"{method}_{label}_frobenius_error"]
                )
        if export and method == "delta-round-mean":
            weights[method] = rounded
            weights["delta-stochastic-mean"] = random
    return metrics, weights


@torch.inference_mode()
def run(args):
    started = time.perf_counter()
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    torch.set_float32_matmul_precision("highest")
    math_model, code_model, base_model = (Weights(path) for path in (args.math, args.code, args.base))
    check_sources(math_model, code_model, base_model)
    sources = {
        key: obj.provenance()
        for key, obj in (("math", math_model), ("code", code_model), ("base", base_model))
    }
    geometry, diagnostics, rounding = [], [], []
    tracked = sorted((int(m[1]), m[3], key) for key in math_model.keys if (m := PROJECTION.match(key)))
    if args.layers is not None:
        tracked = [item for item in tracked if item[0] + 1 in args.layers]
    all_names = ("delta-round-mean", "delta-stochastic-mean")
    exports = (
        {}
        if args.export is None
        else {name: new_export(args.export / name, name, args, sources) for name in all_names}
    )

    generator = torch.Generator(device=args.device).manual_seed(args.seed)

    def measure(layer, name, key):
        base = base_model.tensor(key, args.device)
        a, b = [m.tensor(key, args.device).float() - base for m in (math_model, code_model)]
        rank = min(args.rank, min(a.shape) // 2)
        clip = min(2 * rank + args.oversample, *a.shape)
        if not rank or not a.any() or not b.any():
            raise ValueError(f"degenerate matching weight updates for {key}")
        u_a, s_a, v_a = torch.svd_lowrank(a, q=clip, niter=args.power_iterations)
        u_b, s_b, v_b = torch.svd_lowrank(b, q=clip, niter=args.power_iterations)
        u, s, v = (u_a, u_b), (s_a, s_b), (v_a, v_b)
        energy_a, energy_b = frobenius_sq(a), frobenius_sq(b)
        info = {
            "layer": layer + 1,
            "projection": name,
            "out_dim": a.shape[0],
            "in_dim": a.shape[1],
            "delta_a_frobenius": energy_a.sqrt().item(),
            "delta_b_frobenius": energy_b.sqrt().item(),
            "full_delta_cosine": cosine(a, b).item(),
        }
        for r in sorted({rank, max(1, rank // 4)}):
            geometry.append(info | summarize_geometry(a, b, s_a, s_b, energy_a, energy_b, u, v, r))
        diagnostics.append(
            info
            | {
                "rank": rank,
                "ridge": args.ridge,
            }
            | fit_diagnostics(base, a, b, u, s, v, rank, args.ridge)
            | bf16_mix_geometry(base, a, b)
        )
        if args.rounding or exports:
            metrics, weights = compare_rounding(base, a, b, v, rank, args, bool(exports), generator)
            rounding.append(info | metrics)
            return weights
        return {}

    if exports:
        lookup = {key: (layer, name) for layer, name, key in tracked}
        bundles = list(groups(math_model))
        for ordinal, (layer, ffn, keys) in enumerate(bundles, start=1):
            filename = f"model-{ordinal:05d}-of-{len(bundles):05d}.safetensors"
            output = {name: {} for name in exports}
            for key in keys:
                if key in lookup:
                    weights = measure(*lookup[key], key)
                else:
                    x, y = [m.tensor(key, args.device) for m in (math_model, code_model)]
                    mean = ((x.float() + y.float()) * 0.5).to(x.dtype)
                    weights = {name: mean for name in exports}
                for name, state in output.items():
                    state[key] = weights[name]
            shared = None
            for name, (_, rec) in exports.items():
                path = _serialize(
                    args.export / name, filename, output[name], rec, shared if layer is None else None
                )
                if shared is None:
                    shared = path
            if ffn:
                print(f"exported layer {layer + 1}, {time.perf_counter() - started:.1f}s", flush=True)
        for name, (cfg, record) in exports.items():
            finalize(name, math_model, args.export / name, cfg, record)
    else:
        for index, (layer, name, key) in enumerate(tracked):
            measure(layer, name, key)
            if (index + 1) % 7 == 0:
                print(
                    f"{index + 1}/{len(tracked)} matrices, {time.perf_counter() - started:.1f}s", flush=True
                )

    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    for suffix, rows in (("subspaces", geometry), ("replay", diagnostics), ("rounding", rounding)):
        if not rows:
            continue
        file = out / f"{suffix}.csv"
        with file.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    write_json(
        out / "manifest.json",
        {
            "sources": sources,
            "command": [sys.executable, "-m", "drydistill.delta_geometry", *sys.argv[1:]],
            "rank": args.rank,
            "ridge": args.ridge,
            "oversample": args.oversample,
            "power_iterations": args.power_iterations,
            "rounding": {
                "penalty": args.round_penalty,
                "block": args.round_block,
                "sweeps": args.round_sweeps,
                "ties_only": args.round_ties_only,
            },
            "seed": args.seed,
            "matrix_count": len(tracked),
            "layers": args.layers,
            "evaluation": "replay individual linear projections on synthetic singular-vector inputs",
            "text_tokens": 0,
            "model_forward_passes": 0,
            "training_steps": 0,
            "seconds": time.perf_counter() - started,
            "torch": str(torch.__version__),
            "device": str(args.device),
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--math", type=Path, default=Path("data/models/olmo-math"))
    parser.add_argument("--code", type=Path, default=Path("data/models/olmo-code"))
    parser.add_argument("--base", type=Path, default=Path("data/models/olmo-base"))
    parser.add_argument("--device", type=torch.device, default=torch.device("cpu"))
    parser.add_argument("--rank", type=int, default=64)
    parser.add_argument("--ridge", type=float, default=0.1)
    parser.add_argument("--oversample", type=int, default=32)
    parser.add_argument("--power-iterations", type=int, default=6)
    parser.add_argument("--seed", type=int, default=20261218)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--layers", type=int, nargs="+", help="1-based layer numbers, default all")
    parser.add_argument(
        "--rounding", action="store_true", help="compare nearest and subspace-aware BF16 rounding"
    )
    parser.add_argument("--round-penalty", type=float, default=0.02)
    parser.add_argument("--round-block", type=int, default=64)
    parser.add_argument("--round-sweeps", type=int, default=2)
    parser.add_argument("--round-ties-only", action="store_true", help="restrict flips to exact BF16 ties")
    parser.add_argument(
        "--export", type=Path, help="write the subspace-aware and stochastic mean checkpoints"
    )
    parser.add_argument("--output", type=Path, default=Path("reports/delta_geometry"))
    args = parser.parse_args()
    if args.rank < 1 or not math.isfinite(args.ridge) or args.ridge <= 0:
        parser.error("rank and ridge must be positive")
    if args.export and args.layers:
        parser.error("export requires all layers")
    if not math.isfinite(args.round_penalty) or args.round_penalty < 0:
        parser.error("round penalty must be finite and nonnegative")
    if args.round_block < 1 or args.round_sweeps < 1:
        parser.error("round block and sweep count must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    run(args)


if __name__ == "__main__":
    main()
