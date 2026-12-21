"""Reuse removed SwiGLU up directions behind retained gates at a fixed width."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from .single_export import Student, clock, common_state, file_hash
from .single_probe import dump, inputs, load, projections


def capture_inputs(net, ids, batch):
    saved = [[] for _ in net.model.layers]

    def bind(i):
        def collect(_module, args):
            saved[i].append(args[0].detach().cpu())

        return collect

    hooks = [block.mlp.register_forward_pre_hook(bind(i)) for i, block in enumerate(net.model.layers)]
    try:
        for x in ids.split(batch):
            net.model(input_ids=x, use_cache=False)
    finally:
        for h in hooks:
            h.remove()
    return [torch.cat(items).flatten(0, 1) for items in saved]


def dictionary(gate, down, kept, omitted, neighbors, *, metric="gate_down"):
    """Find retained gates whose output column can express a removed feature."""
    a = F.normalize(gate.float(), dim=1)
    left = (a[omitted] @ a[kept].T).clamp_min(0).square()
    if metric == "gate_down":
        b = F.normalize(down.T.float(), dim=1)
        left *= (b[omitted] @ b[kept].T).square()
    elif metric != "gate":
        raise ValueError(f"Unknown dictionary metric {metric}")
    partners = left.topk(min(neighbors, len(kept)), dim=1).indices
    return torch.arange(len(omitted), device=gate.device).repeat_interleave(
        partners.shape[1]
    ), partners.flatten()


def cg(operator, rhs, steps, tolerance=1e-7):
    """Conjugate gradients for an implicitly specified positive definite system."""
    x = torch.zeros_like(rhs)
    r = rhs.clone()
    p = r.clone()
    squared = r @ r
    desired = squared * tolerance**2
    initial = float(squared)
    residuals = [initial]
    for _ in range(steps):
        if squared <= desired or squared <= torch.finfo(rhs.dtype).tiny:
            break
        applied = operator(p)
        denominator = p @ applied
        if not torch.isfinite(denominator) or denominator <= 0:
            raise FloatingPointError("Nonpositive curvature in the ridge solve")
        alpha = squared / denominator
        x = x + alpha * p
        r = r - alpha * applied
        newer = r @ r
        p = r + (newer / squared) * p
        squared = newer
        residuals.append(float(squared))
    return x, residuals


def transport_operators(design, down, receiver, active_width):
    """Expose the primal map and adjoint without constructing a token×output design matrix."""

    def forward(coeffs):
        h = design.new_zeros((len(design), active_width))
        h.index_add_(1, receiver, design * coeffs)
        return h @ down.T

    def adjoint(residual):
        return (design * (residual @ down).index_select(1, receiver)).sum(0)

    return forward, adjoint


def solve_up(activations, values, down, receiver, donor, residual, ridge, steps):
    """Fit a coupled linear update to up rows, with the gate and down factors fixed."""
    atoms = activations[:, receiver] * values[:, donor]
    norm = atoms.square().sum(0).sqrt() * down[:, receiver].square().sum(0).sqrt()
    scale = norm.clamp_min(max(float(norm.max()) * 1e-7, 1e-12))
    forward, adjoint = transport_operators(atoms / scale[None], down, receiver, down.shape[1])
    rhs = adjoint(residual)
    solution, history = cg(lambda z: adjoint(forward(z)) + ridge * z, rhs, steps)
    coeffs = solution / scale
    return coeffs, {
        "iterations": len(history) - 1,
        "initial_normal_residual": history[0],
        "final_normal_residual": history[-1],
        "atoms": len(coeffs),
    }


def reconstruction_parts(x, gate, up, down):
    x = x.float()
    a, u = F.silu(x @ gate.float().T), x @ up.float().T
    return a, u, (a * u) @ down.float().T


def refit_down(hidden, target, original_down, ridge):
    """Centered least squares in the sample space, preserving unsampled directions."""
    h = hidden.double()
    d = original_down.double()
    err = target.double() - h @ d.T
    lam = (h.square().mean() * len(h)).clamp_min(1e-20) * ridge
    kernel = h @ h.T
    kernel.diagonal().add_(lam)
    step = h.T @ torch.cholesky_solve(err, torch.linalg.cholesky(kernel))
    return (d + step.T).to(original_down.dtype).contiguous()


def apply_directions(up, removed, donor, receiver, coefficient):
    change = up.new_zeros(up.shape, dtype=torch.float32)
    change.index_add_(0, receiver, removed[donor].float() * coefficient[:, None])
    return (up.float() + change).to(up.dtype).contiguous()


def repaired_choices(x, gate, up, down, keep, neighbors, ridge, steps):
    mask = torch.ones(len(gate), device=gate.device, dtype=torch.bool)
    mask[keep] = False
    removed = mask.nonzero().flatten()
    g, u, d = gate[keep], up[keep], down[:, keep].contiguous()
    if not len(removed):
        return {
            "direct": (g, u, d),
            "down_only": (g, u, d),
            "up_only": (g, u, d),
            "up_then_down": (g, u, d),
        }, {}
    a, v, target = reconstruction_parts(x, gate, up, down)
    features = a[:, keep] * v[:, keep]
    residual = target - features @ d.float().T
    donor, receiver = dictionary(gate, down, keep, removed, neighbors)
    coefficient, meta = solve_up(
        a[:, keep], v[:, removed], d.float(), receiver, donor, residual, ridge, steps
    )
    changed = apply_directions(u, up[removed], donor, receiver, coefficient)
    feature_up = a[:, keep] * (x.float() @ changed.float().T)
    down_only = refit_down(features, target, d, ridge)
    down_after = refit_down(feature_up, target, d, ridge)
    meta.update(
        atoms_per_removed=neighbors,
        relative_up_step=float((changed.float() - u.float()).norm() / u.float().norm().clamp_min(1e-20)),
    )
    return {
        "direct": (g, u, d),
        "down_only": (g, u, down_only),
        "up_only": (g, changed, d),
        "up_then_down": (g, changed, down_after),
    }, meta


def window_errors(x, reference, choices):
    error = {}
    _, _, target = reconstruction_parts(x, *reference)
    target_size = float(target.square().sum())
    for name, weights in choices.items():
        _, _, approx = reconstruction_parts(x, *weights)
        error[name] = {"sq": float((target - approx).square().sum()), "reference_sq": target_size}
    return error


def validate_mapping(net, mapping, tokenizer_path, teacher_source):
    stored = mapping["source"]
    if stored != json.loads(teacher_source.read_text()):
        raise ValueError("Mapping must have been exported from the supplied teacher")
    if tokenizer_path.is_file() and file_hash(tokenizer_path) != mapping["factor_calibration_tokenizer"]:
        raise ValueError("Tokenizer differs between teacher and mapping")
    slots = mapping["layers_zero_based"]
    if len(slots) != len(net.model.layers):
        raise ValueError("Mapping does not cover every layer")
    widths = [len(slots[str(i)]["keep"]) for i in range(len(slots))]
    if any(not 0 < w <= net.config.intermediate_size for w in widths):
        raise ValueError("Invalid width in mapping")
    return slots, widths


@torch.inference_mode()
def run(args):
    torch.cuda.set_device(args.device)
    cfg = json.loads(Path("configs/single.json").read_text())
    cfg["models"]["teacher"] = {"path": str(args.teacher)}
    reference = json.loads((args.source / "mapping.json").read_text())
    reference["factor_calibration_tokenizer"] = file_hash(args.source / "tokenizer.json")
    cfg["segment_seed"] = reference["config"]["segment_seed"]
    net, tokenizer = load("teacher", cfg, args.device)
    slots, widths = validate_mapping(
        net, reference, args.teacher / "tokenizer.json", args.teacher / "source.json"
    )
    tokens, _ = inputs(cfg, tokenizer, "train", args.device)
    train = tokens[: args.documents]
    hold, hold_digest = inputs(cfg, tokenizer, "validation", args.device)
    if len(train) != args.documents:
        raise ValueError("The requested number of calibration documents is not available")
    start = clock(args.device)
    xs = capture_inputs(net, train, 4)
    cal = {
        "batches": (len(train) + 3) // 4,
        "seconds": clock(args.device) - start,
        "sha256": hashlib.sha256(train.cpu().numpy().tobytes()).hexdigest(),
    }
    checks = capture_inputs(net, hold[:8], 4)
    names = ("down_only", "up_only", "up_then_down")
    if args.ridge <= 0 or args.neighbors <= 0 or args.steps <= 0:
        raise ValueError("Expected positive ridge, neighbors, and solver steps")
    stock = args.source.name
    prefix = f"{stock}_n{args.documents}_r{args.ridge:g}_k{args.neighbors}_cg{args.steps}"
    width = widths[0] if len(set(widths)) == 1 else widths
    builds = {m: Student(f"{prefix}_{m}", width, args.documents) for m in names}
    layer_records = []
    for i, layer in enumerate(net.model.layers):
        t = clock(args.device)
        g, u, d, _ = projections(layer, True)
        keep = torch.tensor(slots[str(i)]["keep"], device=args.device, dtype=torch.long)
        if not torch.equal(keep, keep.unique(sorted=True)) or keep[0] < 0 or keep[-1] >= len(g):
            raise ValueError("Invalid retained index set")
        fitted, meta = repaired_choices(
            xs[i].to(args.device), g, u, d, keep, args.neighbors, args.ridge, args.steps
        )
        for m in names:
            builds[m].add(i, fitted[m], {"keep": keep.tolist(), **meta}, t)
        local = window_errors(checks[i].to(args.device), (g, u, d), fitted)
        layer_records.append({"layer": i + 1, **meta, "heldout": local})
        print("factor repair", i + 1, "/", len(net.model.layers), flush=True)
    provenance = {
        **cfg,
        "factor_repair": {
            "mask": str(args.source),
            "mask_sha256": file_hash(args.source / "mapping.json"),
            "ridge": args.ridge,
            "neighbors": args.neighbors,
            "steps": args.steps,
            "documents": args.documents,
            "heldout_windows_sha256": hold_digest,
        },
    }
    state = common_state(net)
    results = {
        tag: built.save(args.output, state, provenance, args.teacher, cal) for tag, built in builds.items()
    }
    dump(
        args.results / (prefix + ".json"),
        {
            "layers": layer_records,
            "builds": results,
            "calibration": cal,
            "notes": "Local validation uses first eight windows from paired validation hash; no model selection.",
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--teacher", type=Path, required=True)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--documents", type=int, default=4, choices=(4, 8))
    p.add_argument("--neighbors", type=int, default=4)
    p.add_argument("--ridge", type=float, default=0.1)
    p.add_argument("--steps", type=int, default=12)
    p.add_argument("--device", default="cuda:4")
    p.add_argument("--output", type=Path, default=Path("artifacts/factor_repair"))
    p.add_argument("--results", type=Path, default=Path("results/factor_repair"))
    run(p.parse_args())
