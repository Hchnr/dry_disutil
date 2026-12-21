"""Allocate an exact FFN width budget using leave-one-document-out interventions."""

import argparse
import hashlib
import json
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .prefix_compress import EXTRA_MODELS, energy_ranking, strata
from .single_export import Student, clock, common_state
from .single_probe import capture, dump, inputs, load, projections


def optimal_widths(options, losses, total):
    """Exact bounded integer allocation. Keep a deterministic solution under ties."""
    if len(options) != len(losses) or not len(options):
        raise ValueError("Empty or inconsistent costs")
    if any(len(ws) != len(cs) or not len(ws) for ws, cs in zip(options, losses, strict=True)):
        raise ValueError("Every width must have one cost")
    paths = {0: (0.0, ())}
    remaining_min = sum(min(ws) for ws in options)
    remaining_max = sum(max(ws) for ws in options)
    for ws, cs in zip(options, losses, strict=True):
        remaining_min -= min(ws)
        remaining_max -= max(ws)
        current = {}
        for prior, (value, vector) in paths.items():
            for width, cost in zip(ws, cs, strict=True):
                size = prior + width
                if not size + remaining_min <= total <= size + remaining_max:
                    continue
                candidate = (value + cost, (*vector, width))
                if size not in current or candidate < current[size]:
                    current[size] = candidate
        paths = current
    if total not in paths:
        raise ValueError(f"Unreachable exact width budget {total}")
    return list(paths[total][1])


def load_variable(path, device):
    """Strictly load a checkpoint with compact projections or variable FFN widths."""
    from accelerate import init_empty_weights
    from safetensors.torch import load_file
    from transformers import AutoConfig, AutoModelForCausalLM, GenerationConfig

    cfg = AutoConfig.from_pretrained(path, local_files_only=True)
    if cfg.model_type not in ("qwen2", "llama", "olmo3"):
        raise ValueError(f"Unknown variable-width model type {cfg.model_type}")
    widths = getattr(cfg, "intermediate_sizes", [cfg.intermediate_size] * cfg.num_hidden_layers)
    if len(widths) != cfg.num_hidden_layers or any(w <= 0 for w in widths):
        raise ValueError("Invalid variable-width metadata")
    plans = {
        name: plan
        for name, plan in (("q", getattr(cfg, "compact_query", None)), ("k", getattr(cfg, "compact_key", None)))
        if plan is not None
    }
    with init_empty_weights(include_buffers=False):
        net = AutoModelForCausalLM.from_config(cfg, attn_implementation="sdpa")
        for layer, w in zip(net.model.layers, widths, strict=True):
            if w == cfg.intermediate_size:
                continue
            mlp = layer.mlp
            mlp.gate_proj = nn.Linear(cfg.hidden_size, w, bias=False, device="meta")
            mlp.up_proj = nn.Linear(cfg.hidden_size, w, bias=False, device="meta")
            mlp.down_proj = nn.Linear(w, cfg.hidden_size, bias=False, device="meta")
            mlp.intermediate_size = w
        if plans:
            from .query_compact import install_compact_projections

            install_compact_projections(net, plans)
        if getattr(cfg, "compact_value", None) is not None:
            from .value_compact import install_value_modules

            install_value_modules(net, cfg.compact_value)
    state = load_file(Path(path) / "model.safetensors")
    parameter_names = {name for name, _ in net.named_parameters(remove_duplicate=False)}
    for name, value in state.items():
        if name in parameter_names and value.is_floating_point():
            state[name] = value.to(torch.bfloat16)
    missing, unexpected = net.load_state_dict(state, strict=False, assign=True)
    if set(missing) != ({"lm_head.weight"} if cfg.tie_word_embeddings else set()) or unexpected:
        raise ValueError(f"Non-strict width checkpoint load: {missing}, {unexpected}")
    if plans:
        from .query_compact import validate_compact_gains

        validate_compact_gains(net, plans)
    net.tie_weights()
    if (Path(path) / "generation_config.json").is_file():
        net.generation_config = GenerationConfig.from_pretrained(path, local_files_only=True)
    # RoPE frequency buffers are initialized at their native precision.
    net = net.to(device=device).eval()
    count = sum(p.numel() for p in net.parameters())
    if count != sum(x.numel() for x in state.values()):
        raise ValueError(f"Unexpected number of independent parameters after reloading {path}")
    return net


@contextmanager
def widths_for_batch(net, assignments):
    """Each calibration document uses a mask selected from the other documents."""
    handles = []
    for i, keep in assignments.items():
        mlp = net.model.layers[i].mlp
        _, _, down, _ = projections(net.model.layers[i], True)
        matrix = down.T[keep].transpose(1, 2).contiguous()

        def replace(_module, args, *, slots=keep, down_rows=matrix):
            h = args[0].gather(-1, slots[:, None, :].expand(-1, args[0].shape[1], -1))
            return torch.bmm(h, down_rows.transpose(1, 2))

        handles.append(
            mlp.down_proj.register_forward_hook(lambda module, args, _original, fn=replace: fn(module, args))
        )
    try:
        yield
    finally:
        for h in handles:
            h.remove()


def predictor(net, tokens, indices):
    states = net.model(input_ids=tokens, use_cache=False).last_hidden_state[:, indices]
    return net.lm_head(states).float().log_softmax(dim=-1)


@contextmanager
def save_layer_inputs(net, captured):
    handles = []

    def keep(_module, args, kwargs):
        if not args or kwargs.get("use_cache") or kwargs.get("past_key_values") is not None:
            raise ValueError("Suffix replay requires stateless, positional decoder-layer inputs")
        captured.append((args, dict(kwargs)))

    try:
        for layer in net.model.layers:
            handles.append(layer.register_forward_pre_hook(keep, with_kwargs=True))
        yield
    finally:
        for handle in handles:
            handle.remove()


def predictor_suffix(net, layer_inputs, first_layer, indices):
    """Run the first intervened block and its suffix with the original prefix state."""
    x = layer_inputs[first_layer][0][0]
    for i in range(first_layer, len(layer_inputs)):
        args, kwargs = layer_inputs[i]
        x = net.model.layers[i](x, *args[1:], **kwargs)
    return net.lm_head(net.model.norm(x)[:, indices]).float().log_softmax(dim=-1)


def validation_risk(net, tokens, indices, reference, probabilities, selected, widths):
    masks = {
        i: selected[i][width][1] for i, width in enumerate(widths) if width < net.config.intermediate_size
    }
    with widths_for_batch(net, masks):
        current = predictor(net, tokens, indices)
    return (probabilities * (reference - current)).sum(dim=-1).mean().item()


def refine_widths(initial, grid, steps, risk):
    """Shortlist exchanges from their effects with all other masks active."""
    width_index = {w: i for i, w in enumerate(grid)}
    current = list(initial)
    loss = risk(current)
    trajectory = [{"widths": current, "kl": loss}]
    evaluations = 1
    for _ in range(steps):
        release, allocate = [], []
        for layer, width in enumerate(current):
            idx = width_index[width]
            for delta, candidates in ((-1, release), (1, allocate)):
                if not 0 <= idx + delta < len(grid):
                    continue
                trial = current.copy()
                trial[layer] = grid[idx + delta]
                candidates.append((risk(trial), layer, trial[layer]))
                evaluations += 1
        proposals = sorted(
            (left + right, donor, receiver, narrow, wide)
            for left, donor, narrow in release
            for right, receiver, wide in allocate
            if donor != receiver and current[donor] + current[receiver] == narrow + wide
        )[:8]
        best = loss, current
        for _, donor, receiver, narrow, wide in proposals:
            trial = current.copy()
            trial[donor], trial[receiver] = narrow, wide
            cost = risk(trial)
            evaluations += 1
            best = min(best, (cost, trial))
        if best[0] >= loss - 1e-7:
            break
        loss, current = best
        trajectory.append({"widths": current, "kl": loss})
        print("joint swap", len(trajectory) - 1, "KL", loss, flush=True)
    return current, trajectory, evaluations


def make_curves(
    net, tokens, teacher_h, options, length, pooled=False, suffix_replay=False, position_scheme="sparse"
):
    positions = (
        [0, 7, 31, *range(63, length, 64)] if position_scheme == "sparse" else list(range(7, length, 8))
    )
    indices = torch.tensor(positions, device=tokens.device)
    if indices.numel() == 0 or indices.max() >= length:
        raise ValueError("Prediction positions are outside the calibration window")
    layer_inputs = []
    if suffix_replay:
        with save_layer_inputs(net, layer_inputs):
            reference = predictor(net, tokens, indices)
        if len(layer_inputs) != len(net.model.layers):
            raise ValueError("No single prefix state captured for each layer")
    else:
        reference = predictor(net, tokens, indices)
    probabilities = reference.exp()
    selection = {}
    curve = []
    for i, choices in enumerate(options):
        h = teacher_h[i].reshape(len(tokens), length, -1).to(tokens.device, dtype=torch.float64)
        _, _, down, _ = projections(net.model.layers[i], True)
        full = h @ down.double().T
        ranking = {}
        deploy_order, fold_orders = rank_folds(h, down, pooled)
        for w in choices:
            keep, cross = masks_at_width(deploy_order, fold_orders, w)
            local_rel_mse = []
            for d, hold in enumerate(cross):
                residual = h[d, :, hold] @ down[:, hold].double().T - full[d]
                local_rel_mse.append(float(residual.square().sum() / full[d].square().sum().clamp_min(1e-30)))
            if w == net.config.intermediate_size:
                logits = reference
            else:
                with widths_for_batch(net, {i: cross}):
                    logits = (
                        predictor_suffix(net, layer_inputs, i, indices)
                        if suffix_replay
                        else predictor(net, tokens, indices)
                    )
            kl = (probabilities * (reference - logits)).sum(dim=-1).mean(dim=-1).clamp_min(0)
            ranking[w] = keep, cross, local_rel_mse, kl.tolist()
        selection[i] = ranking
        curve.append({str(w): {"local_rel_mse": ranking[w][2], "kl": ranking[w][3]} for w in choices})
        print("width sweep layer", i + 1, "/", len(options), flush=True)
    return selection, curve, reference, indices


def candidate_masks(documents, down, width, pooled=False):
    """Fit independent deployment and scoring masks from their exact document sets."""
    deploy, folds = rank_folds(documents, down, pooled)
    return masks_at_width(deploy, folds, width)


def masks_at_width(deploy, folds, width):
    return deploy[:width].sort().values, folds[:, :width].sort().values


def rank_folds(documents, down, pooled=False):
    """All candidate widths are nested prefixes of these fixed rankings."""
    n, length, _ = documents.shape
    if n < 2:
        raise ValueError("Cross-fitting requires at least two calibration documents")
    prefix, body = strata(documents.flatten(0, 1), length)
    deploy = energy_ranking(prefix, body, down, "all")
    if pooled:
        return deploy, deploy.expand(n, -1).contiguous()
    doc_ids = torch.arange(n, device=documents.device)
    folds = []
    for i in range(n):
        train_prefix, train_body = strata(documents[doc_ids != i].flatten(0, 1), length)
        folds.append(energy_ranking(train_prefix, train_body, down, "all"))
    return deploy, torch.stack(folds)


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("qwen", *EXTRA_MODELS), default="qwen")
    parser.add_argument("--config", type=Path, default=Path("configs/single.json"))
    parser.add_argument("--device", default="cuda:3")
    parser.add_argument("--width", type=int, default=4096)
    parser.add_argument("--step", type=int, default=256)
    parser.add_argument("--depth", type=int, default=2, help="Width grid radius in aligned steps")
    parser.add_argument("--refine", type=int, default=0, help="Number of joint KL swap rounds")
    parser.add_argument("--segment-seed", type=int)
    parser.add_argument("--suffix-replay", action="store_true", help="Reuse the unchanged layer prefix")
    parser.add_argument("--position-scheme", choices=("sparse", "every8"), default="sparse")
    parser.add_argument(
        "--pooled",
        action="store_true",
        help="Score widths using the same documents that selected each channel mask",
    )
    parser.add_argument(
        "--synthetic",
        choices=("teacher", "ids"),
        help="Replace corpus segments with generated text or sampled token IDs",
    )
    parser.add_argument("--results", type=Path, default=Path("results/width_search"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/width_search"))
    return parser.parse_args()


def synthetic_tokens(net, tokenizer, length, seed, mode, device):
    """Four causal windows with no external text. The token source is part of the protocol."""
    generator = torch.Generator(device=device).manual_seed(seed)
    vocab = min(tokenizer.get_vocab_size(with_added_tokens=False), net.config.vocab_size)
    if mode == "ids":
        return torch.randint(vocab, (4, length), device=device, generator=generator), 0
    prefix = torch.randperm(min(vocab, 8192), device=device, generator=generator)[:4, None]
    sequence = [prefix]
    cache = None
    for _ in range(length - 1):
        out = net(prefix, past_key_values=cache, use_cache=True, logits_to_keep=1)
        cache = out.past_key_values
        candidates = out.logits[:, -1, :vocab].float().topk(min(vocab, 32))
        pick = torch.multinomial((candidates.values / 0.9).softmax(-1), 1, generator=generator)
        prefix = candidates.indices.gather(-1, pick)
        sequence.append(prefix)
    return torch.cat(sequence, dim=1), length - 1


@torch.inference_mode()
def run(args):
    torch.cuda.set_device(args.device)
    cfg = json.loads(args.config.read_text())
    if args.segment_seed is not None:
        cfg["segment_seed"] = args.segment_seed
    path = Path(EXTRA_MODELS.get(args.model, cfg["models"]["qwen"]["path"]))
    cfg["models"][args.model] = {"path": str(path)}
    net, tok = load(args.model, cfg, args.device)
    max_width = net.config.intermediate_size
    count = len(net.model.layers)
    grid = [
        args.width + args.step * i
        for i in range(-args.depth, args.depth + 1)
        if 0 < args.width + args.step * i <= max_width
    ]
    if args.step <= 0 or args.depth < 1 or args.width not in grid or len(grid) < 2 or args.refine < 0:
        raise ValueError("A reduced mean width and nontrivial grid are required")
    generation_passes = 0
    source_clock = clock(args.device)
    if args.synthetic:
        train, generation_passes = synthetic_tokens(
            net, tok, cfg["sequence_length"], cfg["segment_seed"], args.synthetic, args.device
        )
    else:
        train, _ = inputs(cfg, tok, "train", args.device)
        train = train[:4]
    source_seconds = clock(args.device) - source_clock
    start = clock(args.device)
    teacher_h = capture(net, list(range(count)), train, 4)
    stats = {
        "seconds": clock(args.device) - start,
        "batches": 1,
        "sha256": hashlib.sha256(train.cpu().numpy().tobytes()).hexdigest(),
        "real_tokens": train.numel() if args.synthetic is None else 0,
        "synthetic_tokens": train.numel() if args.synthetic else 0,
        "synthetic_mode": args.synthetic,
        "generation_seconds": source_seconds if args.synthetic else 0,
        "autoregressive_forward_batches": generation_passes,
    }
    start = clock(args.device)
    options = [grid] * count
    selection, curves, reference, indices = make_curves(
        net,
        train,
        teacher_h,
        options,
        cfg["sequence_length"],
        args.pooled,
        args.suffix_replay,
        args.position_scheme,
    )
    variants = {
        "uniform": [args.width] * count,
        **{
            tag: optimal_widths(
                options,
                [[np.mean(curves[i][str(w)][tag]) for w in grid] for i in range(count)],
                args.width * count,
            )
            for tag in ("local_rel_mse", "kl")
        },
    }
    probabilities = reference.exp()

    def risk(widths):
        return validation_risk(net, train, indices, reference, probabilities, selection, widths)

    swaps, search_passes = [], 0
    if args.refine:
        variants["joint_kl"], swaps, search_passes = refine_widths(variants["kl"], grid, args.refine, risk)
    elapsed = clock(args.device) - start
    interventions = sum(w < max_width for w in grid)
    pass_count = count * interventions + 2  # Original activation capture and reference logits.
    stats["batches"] = pass_count + len(variants) + search_passes + generation_passes
    full = 2 + len(variants) + search_passes
    stats["calibration_decoder_layer_calls"] = full * count + interventions * (
        count * (count + 1) // 2 if args.suffix_replay else count * count
    )
    stats["seconds"] += elapsed + stats["generation_seconds"]
    common = common_state(net)
    exports = {}
    prefix = f"{args.model}_{args.width}"
    if (args.step, args.depth) != (256, 2):
        prefix += f"_grid{args.step}x{args.depth}"
    if args.refine:
        prefix += f"_refine{args.refine}"
    if args.segment_seed is not None:
        prefix += f"_seed{args.segment_seed}"
    if args.pooled:
        prefix += "_pooled"
    if args.suffix_replay:
        prefix += "_suffix"
    if args.position_scheme != "sparse":
        prefix += "_" + args.position_scheme
    if args.synthetic:
        prefix += f"_synthetic_{args.synthetic}"
    for tag, widths in variants.items():
        name = f"{prefix}_{tag}"
        student = Student(name, args.width if tag == "uniform" else widths, 4)
        kl_total = risk(widths)
        for i, w in enumerate(widths):
            start_layer = clock(args.device)
            keep = selection[i][w][0]
            g, u, d, _ = projections(net.model.layers[i], True)
            student.add(i, (g[keep], u[keep], d[:, keep]), {"keep": keep.tolist(), "width": w}, start_layer)
        provenance = {
            **cfg,
            "selection": "pooled" if args.pooled else "leave-one-document-out",
            "deployment_mask": "all_four_complete_segments",
            "suffix_replay": args.suffix_replay,
            "metric": tag,
            "prediction_positions": indices.tolist(),
            "position_scheme": args.position_scheme,
            "width_grid": grid,
            "real_tokens": stats["real_tokens"],
            "synthetic_tokens": stats["synthetic_tokens"],
            "synthetic_mode": args.synthetic,
        }
        record = student.save(args.output, common, provenance, path, stats)
        exports[tag] = {"widths": widths, "construct": record, "joint_calibration_kl": kl_total}
        print(tag, widths, "cross-fit joint KL", kl_total, flush=True)
    dump(
        args.results / f"{prefix}.json",
        {
            "calibration": stats,
            "grid": grid,
            "curve": curves,
            "students": exports,
            "swaps": swaps,
        },
    )


if __name__ == "__main__":
    run(cli())
