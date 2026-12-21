"""Dense FFN compression with position-conditioned selection and reconstruction."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import torch

from .single_export import Student, clock, common_state
from .single_probe import capture, dump, inputs, load, projections

EXTRA_MODELS = {
    "qwen-instruct": "data/models/qwen-instruct",
    "qwen-1.5b": "data/models/qwen-1.5b",
    "smollm2-360m": "data/models/smollm2-360m",
    "smollm2-360m-instruct": "data/models/smollm2-360m-instruct",
    "olmo-base": "data/models/olmo-base",
}

METHODS = {
    "energy_delete": ("all", "delete"),
    "energy_ridge": ("all", "all"),
    "body_ridge": ("body", "body"),
    "balanced_ridge": ("balanced", "all"),
    "balanced_body_ridge": ("balanced", "body"),
    "energy_constrained": ("all", "constrained"),
    "balanced_constrained": ("balanced", "constrained"),
}


def strata(hidden, length):
    windows = hidden.reshape(-1, length, hidden.shape[-1])
    return windows[:, 0].contiguous(), windows[:, 1:].reshape(-1, hidden.shape[-1]).contiguous()


def energy_ranking(prefix, body, down, rule):
    """Rank estimated per-channel removed output energy without cross-channel cancellation."""
    scale = down.double().square().sum(dim=0)
    p, b = prefix.square().sum(dim=0) * scale, body.square().sum(dim=0) * scale
    if rule == "all":
        score = p + b
    elif rule == "body":
        score = b
    elif rule == "balanced":
        # Estimate the maximum of two within-stratum relative energy losses.
        score = torch.maximum(p / p.sum().clamp_min(1e-30), b / b.sum().clamp_min(1e-30))
    else:
        raise ValueError(f"Unknown selection rule {rule}")
    return score.argsort(descending=True, stable=True)


def energy_keep(prefix, body, down, width, rule):
    return energy_ranking(prefix, body, down, rule)[:width].sort().values


def fit_retained(prefix, body, down, keep, rule, relative_ridge, anchor_prefix=None):
    """Project removed output onto retained activations with a ridge centered at original weights.

    For constrained reconstruction, use the body ridge Hessian to distribute the
    minimum-cost correction that enforces zero prefix error. Solve in sample
    space, so the large Cholesky factors depend on calibration length only.
    """
    retained = down[:, keep]
    if rule == "delete":
        return retained.contiguous(), {}
    original = retained.double().T
    removed_mask = torch.ones(down.shape[1], dtype=torch.bool, device=down.device)
    removed_mask[keep] = False
    dropped = down[:, removed_mask].double().T
    x = torch.cat((prefix, body)) if rule == "all" else body
    a = x[:, keep]
    y = x[:, removed_mask] @ dropped
    regularizer = (a.square().mean() * len(a)).clamp_min(1e-16) * relative_ridge
    kernel = a @ a.T
    kernel.diagonal().add_(regularizer)
    factor = torch.linalg.cholesky(kernel)
    update = a.T @ torch.cholesky_solve(y, factor)
    meta = {"ridge": float(regularizer)}

    if rule == "constrained":
        anchors = prefix if anchor_prefix is None else anchor_prefix
        p = anchors[:, keep]
        py = anchors[:, removed_mask] @ dropped
        norms = p.norm(dim=1, keepdim=True).clamp_min(1e-12)
        p, py = p / norms, py / norms
        directions = p.T - a.T @ torch.cholesky_solve(a @ p.T, factor)
        small = p @ directions
        small = (small + small.T) * 0.5
        values, vectors = torch.linalg.eigh(small)
        active = values > values.abs().max().clamp_min(1e-16) * 1e-10
        axes = vectors[:, active]
        unmet = py - p @ update
        correction = directions @ (axes @ ((axes.T @ unmet) / values[active, None]))
        fitted = p @ (update + correction)
        meta.update(
            constraints=len(p),
            constraint_rank=int(active.sum()),
            prefix_residual_before=float(unmet.square().sum()),
            prefix_residual_after=float((py - fitted).square().sum()),
            correction_weight_relative=float(correction.norm() / original.norm().clamp_min(1e-30)),
        )
        update += correction
    elif rule not in ("all", "body"):
        raise ValueError(f"Unknown reconstruction rule {rule}")

    meta["weight_change_relative"] = float(update.norm() / original.norm().clamp_min(1e-30))
    return (original + update).T.to(down.dtype).contiguous(), meta


def replay_errors(prefix, body, down, keep, fitted):
    """Exact feature-space residual on disjoint teacher inputs, grouped by position."""
    pairs = {}
    for name, h in (("prefix", prefix), ("body", body)):
        full = h @ down.double().T
        err = h[:, keep] @ fitted.double().T - full
        pairs[name] = [float(err.square().sum()), float(full.square().sum())]
    return pairs


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("qwen", *EXTRA_MODELS), default="qwen")
    parser.add_argument("--config", type=Path, default=Path("configs/single.json"))
    parser.add_argument("--device", default="cuda:3")
    parser.add_argument("--width", type=int, default=4096)
    parser.add_argument("--budget", type=int, choices=(4, 8, 16), default=4)
    parser.add_argument(
        "--window", type=int, help="Split the same document tokens into shorter causal windows"
    )
    parser.add_argument("--prefix-probes", type=int, default=0, help="Additional length-one token ID probes")
    parser.add_argument("--regularization", type=float, default=0.01)
    parser.add_argument("--segment-seed", type=int, default=None)
    parser.add_argument("--methods", choices=METHODS, nargs="+", default=list(METHODS))
    parser.add_argument("--output", type=Path, default=Path("artifacts/prefix"))
    parser.add_argument("--results", type=Path, default=Path("results/prefix"))
    return parser.parse_args()


@torch.inference_mode()
def run(args):
    if not math.isfinite(args.regularization) or args.regularization <= 0:
        raise ValueError("Regularization must be finite and positive")
    cfg = json.loads(args.config.read_text())
    source = Path(EXTRA_MODELS.get(args.model, cfg["models"]["qwen"]["path"]))
    cfg["models"][args.model] = {"path": str(source)}
    if args.segment_seed is not None:
        cfg["segment_seed"] = args.segment_seed
    torch.cuda.set_device(args.device)
    start = clock(args.device)
    net, tok = load(args.model, cfg, args.device)
    if (
        net.config.model_type not in ("llama", "qwen2", "olmo3")
        or not 0 < args.width < net.config.intermediate_size
    ):
        raise ValueError("Expected a SwiGLU model with a strictly reduced FFN width")
    if net.config.hidden_act != "silu":
        raise ValueError("The retained gate and up projections must use SiLU")
    if args.budget > max(cfg["calibration"]):
        raise ValueError("Budget exceeds the available fixed calibration batches")
    train, _ = inputs(cfg, tok, "train", args.device)
    train = train[: args.budget]
    sequence_length = cfg["sequence_length"]
    window = args.window if args.window is not None else sequence_length
    if window < 2 or sequence_length % window:
        raise ValueError("Causal window must divide the calibration segment length and include two positions")
    if not 0 <= args.prefix_probes <= tok.get_vocab_size(with_added_tokens=False):
        raise ValueError("Invalid prefix probe budget")
    train_windows = train.reshape(-1, window)
    val, validation_hash = inputs(cfg, tok, "validation", args.device)
    indices = list(range(len(net.model.layers)))
    batch = 2
    t = clock(args.device)
    h = capture(net, indices, train_windows, batch)
    synthetic = None
    if args.prefix_probes:
        pool = torch.arange(tok.get_vocab_size(with_added_tokens=False))
        pool = pool[~torch.isin(pool, train_windows[:, 0].cpu())]
        generator = torch.Generator().manual_seed(cfg["seed"])
        if len(pool) < args.prefix_probes:
            raise ValueError("Insufficient distinct probe IDs outside calibration prefixes")
        probe_ids = pool[torch.randperm(len(pool), generator=generator)[: args.prefix_probes]]
        synthetic = capture(net, indices, probe_ids[:, None].to(args.device), batch=64)
    meta = {
        "seconds": clock(args.device) - t,
        "batches": math.ceil(len(train_windows) / batch) + math.ceil(args.prefix_probes / 64),
        "real_tokens": train.numel(),
        "synthetic_tokens": args.prefix_probes,
        "window": window,
        "synthetic_seed": cfg["seed"],
        "sha256": hashlib.sha256(train.cpu().numpy().tobytes()).hexdigest(),
    }
    v = capture(net, indices, val, batch)
    prefix = f"{args.model}_{args.width}_{args.budget}"
    if args.segment_seed is not None:
        prefix += f"_seed{args.segment_seed}"
    if args.regularization != 0.01:
        prefix += f"_ridge{args.regularization:g}"
    if window != sequence_length:
        prefix += f"_window{window}"
    if args.prefix_probes:
        prefix += f"_probes{args.prefix_probes}"
    students = {tag: Student(f"{prefix}_{tag}", args.width, args.budget) for tag in args.methods}
    replay = {tag: {} for tag in students}
    for i in indices:
        gate, up, down, _ = projections(net.model.layers[i], True)
        p, b = strata(h[i].to(args.device, dtype=torch.float64), window)
        vp, vb = strata(v[i].to(args.device, dtype=torch.float64), sequence_length)
        anchors = (
            None if synthetic is None else torch.cat((p, synthetic[i].to(device=p.device, dtype=p.dtype)))
        )
        kept = {}
        for tag, student in students.items():
            select, fit = METHODS[tag]
            t = clock(args.device)
            if select not in kept:
                kept[select] = energy_keep(p, b, down, args.width, select)
            keep = kept[select]
            fitted, fit_meta = fit_retained(p, b, down, keep, fit, args.regularization, anchor_prefix=anchors)
            spec = {"keep": keep.tolist(), "select": select, "fit": fit, **fit_meta}
            student.add(i, (gate[keep], up[keep], fitted), spec, t)
            replay[tag][i + 1] = replay_errors(vp, vb, down, keep, fitted)
        print(f"{args.model} layer {i + 1}/{len(indices)}", flush=True)
    shared = common_state(net)
    config = {
        **cfg,
        "prefix_compress": {
            "selection": "position-conditioned energy",
            "ridge_relative": args.regularization,
            "prefix_length": 1,
            "window": window,
            "extra_synthetic_tokens": args.prefix_probes,
        },
    }
    builds = {tag: info.save(args.output, shared, config, source, meta) for tag, info in students.items()}
    dump(
        args.results / (prefix + ".json"),
        {
            "validation_sha256": validation_hash,
            "calibration": meta,
            "replay": replay,
            "builds": builds,
            "seconds": clock(args.device) - start,
            "peak_gpu_bytes": torch.cuda.max_memory_allocated(args.device),
        },
    )


if __name__ == "__main__":
    run(parse_args())
