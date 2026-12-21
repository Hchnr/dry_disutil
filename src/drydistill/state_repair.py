"""Closed-form FFN recovery along the actual compressed trajectory."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from .factor_repair import refit_down, validate_mapping
from .single_export import Student, clock, common_state, file_hash
from .single_probe import dump, inputs, load, projections
from .width_search import save_layer_inputs

METHODS = ("refresh", "transport", "norm_transport")


def rms(x):
    return x.square().mean(dim=-1, keepdim=True).sqrt()


def at_original_radius(raw, post, gamma):
    """Lift a normalized target onto the sphere of the current FFN output.

    With epsilon zero, RMSNorm of this point is the projection of the target
    onto the gamma-weighted RMS sphere. The lift keeps the native raw scale.
    """
    scale = torch.where(gamma.abs() > 1e-12, gamma, torch.ones_like(gamma))
    direction = torch.where(gamma.abs() > 1e-12, post / scale, 0.0)
    radius = rms(raw)
    normalized = direction / rms(direction).clamp_min(1e-12)
    return torch.where(rms(direction) > 1e-12, radius * normalized, raw)


def correction_target(dense_raw, skip, teacher_block, norm, method, blend):
    """Return desired branch values for regression in raw coordinates."""
    dense = dense_raw.float()
    if method == "refresh":
        return dense
    desired = teacher_block.float() - skip.float()
    if norm is None:
        return torch.lerp(dense, desired, blend)
    normalized_dense = norm(dense_raw).float()
    post = torch.lerp(normalized_dense, desired, blend)
    if method == "norm_transport":
        return at_original_radius(dense, post, norm.weight.float())
    gamma = norm.weight.float()
    inv = torch.where(gamma.abs() > 1e-12, 1 / gamma, torch.zeros_like(gamma))
    scale = (dense.square().mean(-1, keepdim=True) + norm.variance_epsilon).sqrt()
    return dense + (post - normalized_dense) * scale * inv


def gather_reference(net, tokens):
    layer_inputs, targets = [], []
    hooks = []
    try:
        for layer in net.model.layers:
            hooks.append(layer.register_forward_hook(lambda _m, _args, output: targets.append(output)))
        with save_layer_inputs(net, layer_inputs):
            net.model(input_ids=tokens, use_cache=False)
    finally:
        for h in hooks:
            h.remove()
    if len(targets) != len(net.model.layers) or len(layer_inputs) != len(targets):
        raise ValueError("Reference is incomplete")
    return layer_inputs, targets


def adapt_layer(layer, args, kwargs, hidden, keep, teacher_block, method, ridge, blend):
    # Qwen/Llama normalize immediately before the MLP. OLMo 3 normalizes its
    # output branch. The residual addition sits outside the MLP in both cases.
    norm = getattr(layer, "post_feedforward_layernorm", None)
    captured = {}
    handles = []

    def keep_skip(_module, inputs):
        captured["skip"] = inputs[0]

    def keep_activations(_module, inputs):
        captured["h"] = inputs[0]

    g, u, d, _ = projections(layer, norm is None)
    prior = d.index_select(1, keep).contiguous()

    def update(_layer, _inputs, raw):
        h = captured["h"].index_select(-1, keep)
        # A full-width block has no locally dropped feature, though it can
        # still absorb earlier drift in the transport variants.
        if keep.numel() == d.shape[1] and method == "refresh":
            captured["weight"] = prior
            captured["local_relative_sq"] = 0.0
            return raw
        target = correction_target(raw, captured["skip"], teacher_block, norm, method, blend)
        std = rms(raw.float()).flatten()
        if norm is not None and method == "norm_transport":
            # The scale of the unnormalized branch can vary by position.
            # Apply a bounded RMS-ratio weight corresponding to post-norm error.
            weighting = (std.median().clamp_min(1e-9) / std.clamp_min(1e-9)).clamp(0.25, 4.0)[:, None]
        else:
            weighting = h.new_ones((h.numel() // h.shape[-1], 1))
        next_down = refit_down(
            h.flatten(0, 1).float() * weighting, target.flatten(0, 1) * weighting, prior, ridge
        )
        restored = F.linear(h, next_down)
        baseline = (F.linear(h, prior).float() - target).square().sum()
        remains = (restored.float() - target).square().sum()
        captured["local_relative_sq"] = float(remains / baseline.clamp_min(1e-12))
        captured["weight"] = next_down
        return restored

    try:
        skip_site = layer.post_attention_layernorm if norm is None else layer.mlp
        handles.append(skip_site.register_forward_pre_hook(keep_skip))
        handles.append(layer.mlp.down_proj.register_forward_pre_hook(keep_activations))
        handles.append(layer.mlp.register_forward_hook(update))
        result = layer(hidden, *args[1:], **kwargs)
    finally:
        for handle in handles:
            handle.remove()
    dnew = captured["weight"]
    error = (result.float() - teacher_block.float()).square().sum()
    scale = teacher_block.float().square().sum().clamp_min(1e-12)
    return (
        result,
        (g[keep], u[keep], dnew),
        {
            "target_remaining_error": captured["local_relative_sq"],
            "relative_block_error": float(error / scale),
            "relative_down_step": float(
                (dnew.float() - prior.float()).norm() / prior.float().norm().clamp_min(1e-10)
            ),
        },
    )


@torch.inference_mode()
def run(args):
    if args.ridge <= 0 or not 0 <= args.blend <= 1:
        raise ValueError("Use positive ridge and a blend in [0,1]")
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
    tokens = tokens[: args.documents]
    if len(tokens) != args.documents:
        raise ValueError("Insufficient calibration documents")
    start = clock(args.device)
    layer_inputs, teacher_targets = gather_reference(net, tokens)
    cal = {
        "batches": 2,
        "layer_forwards": len(widths) * 2,
        "seconds": clock(args.device) - start,
        "sha256": hashlib.sha256(tokens.cpu().numpy().tobytes()).hexdigest(),
    }
    common = common_state(net)
    prefix = f"{args.source.name}_n{args.documents}_r{args.ridge:g}_blend{args.blend:g}"
    width = widths[0] if len(set(widths)) == 1 else widths
    report = {}
    for method in args.methods:
        if method == "norm_transport" and not hasattr(net.model.layers[0], "post_feedforward_layernorm"):
            raise ValueError("Norm transport is only applicable to post-normalized FFN branches")
        begin = clock(args.device)
        hidden = layer_inputs[0][0][0]
        student = Student(f"{prefix}_{method}", width, args.documents)
        per_layer = {}
        for i, layer in enumerate(net.model.layers):
            t = clock(args.device)
            args_layer, kwargs = layer_inputs[i]
            keep = torch.tensor(slots[str(i)]["keep"], device=args.device, dtype=torch.long)
            if (
                not torch.equal(keep, keep.unique(sorted=True))
                or keep[0] < 0
                or keep[-1] >= net.config.intermediate_size
            ):
                raise ValueError("Invalid retained index set")
            hidden, weights, info = adapt_layer(
                layer, args_layer, kwargs, hidden, keep, teacher_targets[i], method, args.ridge, args.blend
            )
            student.add(i, weights, {"keep": keep.tolist(), **info}, t)
            per_layer[i + 1] = info
            print(method, i + 1, "/", len(widths), "block sq", info["relative_block_error"], flush=True)
        stage_cal = {**cal, "seconds": cal["seconds"] + clock(args.device) - begin}
        config = {
            **cfg,
            "state_repair": {
                "source": str(args.source),
                "source_sha256": file_hash(args.source / "mapping.json"),
                "method": method,
                "ridge": args.ridge,
                "blend": args.blend,
                "real_tokens": tokens.numel(),
            },
        }
        record = student.save(args.output, common, config, args.teacher, stage_cal)
        report[method] = {"build": record, "layers": per_layer, "calibration": stage_cal}
    dump(args.results / f"{prefix}.json", report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--teacher", type=Path, required=True)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS[:2]))
    p.add_argument("--blend", type=float, default=0.5)
    p.add_argument("--ridge", type=float, default=0.1)
    p.add_argument("--documents", type=int, choices=(4, 8), default=4)
    p.add_argument("--device", default="cuda:7")
    p.add_argument("--output", type=Path, default=Path("artifacts/state_repair"))
    p.add_argument("--results", type=Path, default=Path("results/state_repair"))
    run(p.parse_args())
