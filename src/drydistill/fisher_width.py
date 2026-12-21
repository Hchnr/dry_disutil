"""Share teacher Fisher vector-Jacobian products across nested FFN widths."""

import argparse
import hashlib
import itertools
import json
import math
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr

from .eval_score import collate, score_batch, wiki_windows
from .prefix_compress import EXTRA_MODELS
from .single_export import Student, clock, common_state
from .single_probe import dump, inputs, load, projections
from .width_search import (
    load_variable,
    masks_at_width,
    optimal_widths,
    predictor,
    rank_folds,
    validation_risk,
    widths_for_batch,
)


@contextmanager
def capture_ffn(net, activations, outputs):
    """Expose FFN branch outputs while keeping every model parameter frozen."""
    handles = []

    def hook(_module, args, result):
        activations.append(args[0].detach())
        if not result.requires_grad:
            result.requires_grad_(True)
        outputs.append(result)
        return result

    try:
        for layer in net.model.layers:
            handles.append(layer.mlp.down_proj.register_forward_hook(hook))
        yield
    finally:
        for handle in handles:
            handle.remove()


def score_probe(log_prob, probability, generator):
    """An independent signed draw from each teacher next-token distribution."""
    batch, positions, vocab = probability.shape
    sampled = torch.multinomial(
        probability.reshape(batch * positions, vocab), 1, generator=generator
    ).reshape(batch, positions, 1)
    sign = torch.randint(0, 2, (batch, positions), device=probability.device, generator=generator)
    return (log_prob.gather(-1, sampled).squeeze(-1) * (2 * sign - 1)).sum()


def project_removals(gradient, activation, down, removed):
    """Get every width's signed output change, keeping documents separate."""
    contributions = ((gradient @ down) * activation).sum(dim=1)
    return -(removed @ contributions[:, :, None]).squeeze(-1).T


@torch.no_grad()
def mask_families(net, activations, grid):
    """Compute deployment and cross-fitted masks exactly as the exhaustive comparator."""
    choices, removed_masks = [], []
    for layer, h in zip(net.model.layers, activations, strict=True):
        _, _, down, _ = projections(layer, True)
        exact_h = h.double()
        deploy, folds = rank_folds(exact_h, down)
        keep_vectors = [masks_at_width(deploy, folds, width) for width in grid]
        choices.append(dict(zip(grid, keep_vectors, strict=True)))
        removed = torch.ones((h.shape[0], len(grid), h.shape[-1]), device=h.device, dtype=torch.float32)
        for i, (_deploy, cross) in enumerate(keep_vectors):
            removed[:, i].scatter_(1, cross, 0.0)
        removed_masks.append(removed)
    return choices, removed_masks


def collect_sketch(net, tokens, positions, grid, probes, seed, timings=None):
    """Estimate Fisher quadratic risks on the teacher, with no optimizer or parameter gradients."""
    net.requires_grad_(False)
    activations, outputs = [], []
    start = clock(tokens.device) if timings is not None else 0.0
    with capture_ffn(net, activations, outputs):
        log_prob = predictor(net, tokens, positions)
    reference = log_prob.detach()
    probability = reference.exp()
    teacher_end = clock(tokens.device) if timings is not None else 0.0
    masks, removed = mask_families(net, activations, grid)
    mask_end = clock(tokens.device) if timings is not None else 0.0
    if timings is not None:
        timings["teacher_forward_seconds"] = teacher_end - start
        timings["mask_fitting_seconds"] = mask_end - teacher_end
        timings["elapsed_seconds_at_probes"] = {}
    generator = torch.Generator(device=tokens.device).manual_seed(seed)
    with torch.no_grad():
        hidden = [h.float() for h in activations]
        downstream = [layer.mlp.down_proj.weight.float() for layer in net.model.layers]
    probes_by_layer = []
    for index in range(probes):
        scalar = score_probe(log_prob, probability, generator)
        grad = torch.autograd.grad(scalar, outputs, retain_graph=index + 1 < probes)
        with torch.no_grad():
            direction = [
                project_removals(g.float(), h, d, mask)
                for g, h, d, mask in zip(grad, hidden, downstream, removed, strict=True)
            ]
            probes_by_layer.append(torch.stack(direction).cpu())
        r = index + 1
        if timings is not None and (r in (4, 8, 16, 32, 64, 128) or r == probes):
            timings["elapsed_seconds_at_probes"][str(r)] = clock(tokens.device) - start
    # Energy is a mean per prediction position, document and probe. Taking the
    # mean before squaring would erase signal across independent documents.
    sketches = torch.stack(probes_by_layer, dim=2).numpy().astype(np.float64)
    sketches *= math.sqrt(0.5 / len(positions))
    return sketches, masks, reference


def fisher_individual(sketches):
    """Approximate one-layer KL on the same grid and documents."""
    return np.square(sketches).mean(axis=(-2, -1))


def fisher_joint(sketches, vector):
    """Compute a first-order joint KL estimate, including between-layer products."""
    return float(np.square(sketches[np.arange(len(vector)), vector].sum(axis=0)).mean())


def swap_neighborhood(current, grid):
    """Enumerate deterministic one-step swaps with exactly the same width budget."""
    indices = [grid.index(w) for w in current]
    for left, right in itertools.permutations(range(len(current)), 2):
        a, b = indices[left], indices[right]
        if a == 0 or b + 1 == len(grid):
            continue
        if grid[a - 1] + grid[b + 1] != grid[a] + grid[b]:
            continue
        choice = list(current)
        choice[left], choice[right] = grid[a - 1], grid[b + 1]
        yield choice


def search_joint(start, grid, objective, rounds, verify=None, shortlist=4):
    """Rank fixed-cost swaps by a cheap joint surrogate and optionally check true KL."""
    current = list(start)
    evaluate = objective if verify is None else verify
    risk = evaluate(current)
    checks = 1
    trajectory = [{"widths": current, "loss": risk, "surrogate": objective(current)}]
    for _ in range(rounds):
        arrivals = sorted((objective(v), v) for v in swap_neighborhood(current, grid))[:shortlist]
        if not arrivals:
            break
        if verify is None:
            best_risk, best = arrivals[0]
        else:
            best_risk, best = min((evaluate(v), v) for _, v in arrivals)
            checks += len(arrivals)
        if best_risk >= risk - 1e-9:
            break
        current, risk = best, best_risk
        trajectory.append({"widths": current, "loss": risk, "surrogate": objective(current)})
    return current, trajectory, checks


@torch.inference_mode()
def exact_curve(net, tokens, positions, grid, masks, reference):
    """One real model intervention per layer and width. All masks use held-out ranking."""
    kl = []
    probability = reference.exp()
    for layer, widths in enumerate(masks):
        curve = []
        for w in grid:
            intervention = {layer: widths[w][1]} if w < net.config.intermediate_size else {}
            with widths_for_batch(net, intervention):
                current = predictor(net, tokens, positions)
            error = (probability * (reference - current)).sum(dim=-1).mean(dim=-1).clamp_min(0)
            curve.append(error.cpu().tolist())
        kl.append(curve)
    return np.asarray(kl, dtype=np.float64)


def curve_agreement(approx, exact, grid):
    def rho(left, right):
        if np.ptp(left) > 0 and np.ptp(right) > 0:
            return float(spearmanr(left, right).statistic)
        return None

    return {
        "layer_width_spearman": rho(approx.ravel(), exact.ravel()),
        "within_width_spearman_across_layers": {
            str(w): rho(a, b) for w, a, b in zip(grid, approx.T, exact.T, strict=True)
        },
        "mean_fisher_over_mean_true": float(approx.mean() / max(1e-30, exact.mean())),
    }


@torch.inference_mode()
def save_students(net, variants, masks, args, cfg, source, stats):
    common = common_state(net)
    records = {}
    for tag, widths in variants.items():
        name = f"{args.model}_{args.width}_{tag}"
        student = Student(name, widths, stats["documents"])
        for i, w in enumerate(widths):
            start = clock(args.device)
            keep = masks[i][w][0]
            g, u, d, _ = projections(net.model.layers[i], True)
            student.add(i, (g[keep], u[keep], d[:, keep]), {"keep": keep.tolist(), "width": w}, start)
        metadata = {
            **cfg,
            "fisher_width": {
                "method": tag,
                "seed": args.seed,
                **stats,
                "candidate_vjp_sweeps": stats["candidate_vjp_sweeps"][tag],
            },
        }
        record = student.save(
            args.output,
            common,
            metadata,
            source,
            {
                "sha256": stats["calibration_sha256"],
                "batches": stats["sketch_forwards"] + stats["extra_search_forwards"].get(tag, 0),
                "seconds": stats["sketch_seconds"],
            },
        )
        records[tag] = {"checkpoint": str(args.output / name), **record}
    return records


@torch.inference_mode()
def evaluate_development(args, cfg, tokenizer, teacher, exports):
    tokens, digest = inputs(cfg, tokenizer, "validation", args.device)
    length = cfg["sequence_length"]
    windows = [next(wiki_windows(str(i), ids, length)) for i, ids in enumerate(tokens.tolist())]
    prepared = [collate(windows[i : i + 2], length - 1) for i in range(0, len(windows), 2)]
    estimates = {}
    for label, path in (("teacher", None), *((name, x["checkpoint"]) for name, x in exports.items())):
        net = teacher if path is None else load_variable(path, args.device)
        per_doc = (
            torch.cat(
                [
                    score_batch(net, batch, chunk=512, fused=False).reshape(len(batch.rows), length - 1).cpu()
                    for batch in prepared
                ]
            )
            .double()
            .mean(dim=1)
            .numpy()
        )
        estimates[label] = {
            "nll_per_document": per_doc.tolist(),
            "nll": float(per_doc.mean()),
            "ppl": float(np.exp(per_doc.mean())),
            "forward_batches": len(prepared),
        }
        print("development", label, "PPL", estimates[label]["ppl"], flush=True)
        del net
    draws = np.random.default_rng(args.seed).integers(len(windows), size=(10_000, len(windows)))
    reference = np.asarray(estimates["uniform"]["nll_per_document"])
    for estimate in estimates.values():
        diff = np.asarray(estimate["nll_per_document"]) - reference
        estimate["nll_delta_uniform_ci95"] = np.quantile(diff[draws].mean(axis=1), [0.025, 0.975]).tolist()
    return {"sha256": digest, "models": estimates}


def run(args):
    torch.cuda.set_device(args.device)
    cfg = json.loads(args.config.read_text())
    cfg["segment_seed"] = args.segment_seed if args.segment_seed is not None else cfg["segment_seed"]
    src = Path(EXTRA_MODELS.get(args.model, cfg["models"]["qwen"]["path"]))
    cfg["models"][args.model] = {"path": str(src)}
    net, tokenizer = load(args.model, cfg, args.device)
    tokens, _ = inputs(cfg, tokenizer, "train", args.device)
    tokens = tokens[:4].contiguous()
    length = tokens.shape[1]
    positions = torch.tensor(
        sorted({p for p in (0, 7, 31, *range(63, length, 64)) if p < length}), device=args.device
    )
    maximum = net.config.intermediate_size
    grid = [
        args.width + args.step * k
        for k in range(-args.depth, args.depth + 1)
        if 0 < args.width + args.step * k <= maximum
    ]
    if args.width not in grid or len(grid) < 2 or len(tokens) < 2:
        raise ValueError("Need a valid width grid and independent documents")

    torch.cuda.reset_peak_memory_stats(args.device)
    start = clock(args.device)
    timings = {}
    sketches, masks, sketch_reference = collect_sketch(
        net, tokens, positions, grid, args.probes, args.seed, timings
    )
    sketch_seconds = clock(args.device) - start
    sketch_memory = torch.cuda.max_memory_allocated(args.device)
    print("sketch seconds", sketch_seconds, "peak allocated bytes", sketch_memory, flush=True)
    torch.cuda.reset_peak_memory_stats(args.device)
    start = clock(args.device)
    with torch.inference_mode():
        reference = predictor(net, tokens, positions)
    true = exact_curve(net, tokens, positions, grid, masks, reference)
    true_seconds = clock(args.device) - start
    true_memory = torch.cuda.max_memory_allocated(args.device)
    print("exact grid seconds", true_seconds, "peak allocated bytes", true_memory, flush=True)
    approx = fisher_individual(sketches)
    nl = len(net.model.layers)
    options = [grid] * nl
    total = nl * args.width
    width_index = {w: i for i, w in enumerate(grid)}
    uniform = [args.width] * nl
    fisher = optimal_widths(options, approx, total)
    exact = optimal_widths(options, true.mean(axis=-1), total)

    def index(widths):
        return [width_index[w] for w in widths]

    def joint_cost(widths):
        return fisher_joint(sketches, index(widths))

    probability = reference.exp()

    @torch.inference_mode()
    def true_joint(widths):
        return validation_risk(net, tokens, positions, reference, probability, masks, widths)

    start = clock(args.device)
    joint, joint_history, _ = search_joint(fisher, grid, joint_cost, args.rounds)
    verified, checked_history, forwards = search_joint(
        fisher, grid, joint_cost, min(args.rounds, 3), true_joint, args.shortlist
    )
    joint_seconds = clock(args.device) - start
    variants = {
        "uniform": uniform,
        "true_kl": exact,
        "fisher_additive": fisher,
        "fisher_joint": joint,
        "fisher_checked": verified,
    }
    used_probes = {"uniform": 0, "true_kl": 0, **{k: args.probes for k in variants if k.startswith("fisher")}}
    for count in (4, 8, 16):
        if count < args.probes:
            label = f"fisher_additive_{count}"
            variants[label] = optimal_widths(options, fisher_individual(sketches[:, :, :count]), total)
            used_probes[label] = count
    stats = {
        "teacher_parameter_gradients": sum(p.requires_grad for p in net.parameters()),
        "probe_count": args.probes,
        "sketch_forwards": 1,
        "vjp_sweeps": args.probes,
        "candidate_vjp_sweeps": used_probes,
        "grad_inference_max_abs_log_probability_difference": float(
            (sketch_reference - reference).abs().max()
        ),
        "sketch_seconds": sketch_seconds,
        "sketch_peak_bytes": sketch_memory,
        "exact_grid_forwards": 1 + nl * len(grid),
        "exact_grid_seconds": true_seconds,
        "exact_grid_peak_bytes": true_memory,
        "joint_comparison_forwards": len(variants),
        "joint_search_seconds": joint_seconds,
        "extra_search_forwards": {"true_kl": nl * len(grid), "fisher_checked": forwards},
        "documents": len(tokens),
        "real_tokens": tokens.numel(),
        "calibration_sha256": hashlib.sha256(tokens.cpu().numpy().tobytes()).hexdigest(),
        "positions": positions.tolist(),
        "grid": grid,
        "device": torch.cuda.get_device_name(args.device),
        "sketch_timing_breakdown": timings,
    }
    comparisons = {
        name: {
            "widths": w,
            "surrogate_joint_kl": joint_cost(w),
            "sum_single_fisher": float(approx[np.arange(nl), index(w)].sum()),
            "sum_single_exact_kl": float(true.mean(axis=-1)[np.arange(nl), index(w)].sum()),
            "true_joint_calibration_kl": true_joint(w),
        }
        for name, w in variants.items()
    }
    convergence = {
        str(r): curve_agreement(fisher_individual(sketches[:, :, :r]), true.mean(axis=-1), grid)
        for r in sorted({r for r in (4, 8, 16, 32, 64, 128, args.probes) if r <= args.probes})
    }
    result = {
        "calibration": stats,
        "layer_width_curves": {
            "estimated_fisher_kl": approx.tolist(),
            "heldout_probe_kl": true.tolist(),
        },
        "curves_by_probe_count": convergence,
        "compression": comparisons,
        "joint_surrogate_trajectory": joint_history,
        "verified_trajectory": checked_history,
    }
    dump(args.results, result)
    exports = save_students(net, variants, masks, args, cfg, src, stats)
    result["exports"] = exports
    result["development"] = evaluate_development(args, cfg, tokenizer, net, exports)
    dump(args.results, result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("qwen", *EXTRA_MODELS), default="qwen")
    parser.add_argument("--config", type=Path, default=Path("configs/single.json"))
    parser.add_argument("--device", default="cuda:1")
    parser.add_argument("--width", type=int, default=4096)
    parser.add_argument("--step", type=int, default=256)
    parser.add_argument("--depth", type=int, default=2)
    parser.add_argument("--seed", type=int, default=20261218)
    parser.add_argument("--segment-seed", type=int)
    parser.add_argument("--probes", type=int, default=32)
    parser.add_argument("--rounds", type=int, default=8)
    parser.add_argument("--shortlist", type=int, default=4)
    parser.add_argument("--results", type=Path, default=Path("results/fisher_width/qwen.json"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/fisher_width"))
    args = parser.parse_args()
    if min(args.probes, args.step, args.depth, args.shortlist) < 1 or args.rounds < 0:
        parser.error("probes, step, depth and shortlist must be positive; rounds must be nonnegative")
    run(args)


if __name__ == "__main__":
    main()
