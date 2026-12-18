"""M1-S. Freeze all weight-only predictions before reading probe activations."""

import argparse
import hashlib
import json
import time
import os
from pathlib import Path

import numpy as np
from scipy.stats import rankdata
import torch
from torch import Tensor

from .eval_data import wiki_segments
from .single import Edges, candidates, score_edges


def dump(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2) + "\n")
    tmp.replace(path)


def arguments(description: str):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", type=Path, default=Path("configs/single.json"))
    parser.add_argument("--results", type=Path, default=Path("results/s"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch", type=int, default=2)
    return parser


def load(name: str, cfg: dict, device: str):
    from transformers import AutoModelForCausalLM
    from tokenizers import Tokenizer

    path = Path(cfg["models"][name]["path"])
    tok = Tokenizer.from_file(str(path / "tokenizer.json"))
    net = AutoModelForCausalLM.from_pretrained(
        path, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa"
    )
    return net.eval().to(device), tok


def inputs(cfg: dict, tokenizer, split: str, device: str):
    n = max(cfg["calibration"]) if split == "train" else cfg["validation_count"]
    segments = wiki_segments(
        tokenizer,
        split=split,
        count=n,
        length=cfg["sequence_length"],
        seed=cfg["segment_seed"],
        root=cfg["data_root"],
    )
    ids = torch.tensor(segments, device=device, dtype=torch.long)
    return ids, hashlib.sha256(np.asarray(segments, dtype="<i8").tobytes()).hexdigest()


def projections(layer, pre_norm: bool):
    mlp = layer.mlp
    gain = layer.post_attention_layernorm.weight if pre_norm else None
    return (mlp.gate_proj.weight, mlp.up_proj.weight, mlp.down_proj.weight, gain)


def capture(net, selected: list[int], tokens: Tensor, batch: int = 2):
    """Capture teacher h without lm_head or generation. Keys are zero-based."""
    storage = {i: [] for i in selected}
    handles = []
    for idx in selected:

        def record(_layer, args, index=idx):
            storage[index].append(args[0].detach().flatten(0, 1).cpu())

        handles.append(net.model.layers[idx].mlp.down_proj.register_forward_pre_hook(record))
    try:
        for x in tokens.split(batch):
            net.model(input_ids=x, use_cache=False)
    finally:
        for h in handles:
            h.remove()
    return {i: torch.cat(values) for i, values in storage.items()}


def gram(h: Tensor) -> Tensor:
    h = h.float()
    return (h.T @ h) / len(h)


def weighted_gain(actual: Edges, pick: Tensor, coeff: Tensor) -> tuple[dict, np.ndarray]:
    """Ratio of summed losses; use the *unconstrained* predicted coefficient."""
    rows = torch.arange(len(pick), device=pick.device)
    ix = (rows, pick)
    a, b, ab = actual.kii[ix], actual.kjj[ix], actual.kij[ix]
    scale = actual.norm_down2[ix].double()
    valid = (a > 0) & (scale > 0)
    c = coeff[ix]
    delta = 2 * c * ab - c.square() * b
    gain = torch.where(valid, delta / a, torch.nan)
    ok = gain[valid]
    if not len(ok):
        return {
            "valid": 0,
            "median": None,
            "negative_fraction": None,
            "weighted": None,
        }, gain.cpu().numpy()
    return {
        "valid": int(valid.sum()),
        "median": ok.quantile(0.5).item(),
        "negative_fraction": (ok < 0).double().mean().item(),
        "weighted": (delta[valid] @ scale[valid] / (a[valid] @ scale[valid])).item(),
    }, gain.cpu().numpy()


def _spearman(x: Tensor, y: Tensor):
    a, b = [rankdata(t.cpu().numpy(), axis=1) for t in (x, y)]
    a -= a.mean(axis=1, keepdims=True)
    b -= b.mean(axis=1, keepdims=True)
    denom = np.sqrt((a * a).sum(1) * (b * b).sum(1))
    good = denom > 0
    return float(np.mean((a * b).sum(1)[good] / denom[good])) if good.any() else None


def _screen(even: Edges, full: Edges, guard: float):
    """Audit lazy lower-bound screening against exhaustive finite quadrature."""
    lo, exact = even.error, full.error
    pos = lo.argsort(dim=1)
    ordered = exact.gather(1, pos)
    previous = torch.cat(
        (torch.full_like(ordered[:, :1], torch.inf), ordered.cummin(1).values[:, :-1]), dim=1
    )
    active = lo.gather(1, pos) <= previous * (1 + guard)
    active[:, 0] = True
    selected = ordered.masked_fill(~active, torch.inf).min(1).values
    return {
        "counterfactual_fraction_skipped": (~active).double().mean().item(),
        "full_integral_count": exact.numel(),
        "wrong_best": (selected > exact.min(1).values * (1 + guard) + 1.0e-18).sum().item(),
        "numerical_bound_violations": ((lo > exact * (1 + guard) + 1.0e-18) & even.allowed).sum().item(),
    }


def predictions(weights, cfg: dict, index: int):
    gate, up, down, gain = weights
    seed = cfg["seed"] + index
    gen = torch.Generator(device=gate.device).manual_seed(seed)
    selected = torch.randperm(len(gate), generator=gen, device=gate.device)[: cfg["probe_rows"]]
    src, dst = candidates(gate, up, seed, cfg["near"], cfg["random"], rows=selected)
    full = score_edges(gate, up, down, src, dst, gain, order=cfg["order"])
    even = score_edges(gate, up, down, src, dst, gain, even=True)
    strategies = {
        "weight": full.error.argmin(1),
        "even": even.error.argmin(1),
        "cosine": torch.zeros_like(selected),
        "random": torch.randint(0, dst.shape[1], (len(src),), generator=gen, device=src.device),
    }
    return full, even, strategies


def audit_candidates(weights, full: Edges, cfg: dict, rows: int = 8):
    """Compare a fixed prefix to all m-1 replacements; audit only, no tuning."""
    gate, up, down, gain = weights
    chosen = full.src[:rows, 0]
    n = len(chosen)
    all_ids = torch.arange(len(gate), device=gate.device)[None, :].expand(n, -1)
    dst = all_ids[all_ids != chosen[:, None]].view(n, -1)
    exact = score_edges(gate, up, down, chosen[:, None].expand_as(dst), dst, gain, order=cfg["order"])
    best = exact.error.min(1).values
    actual = full.error[:n].min(1).values
    default = full.norm_down2[:n, 0] * full.kii[:n, 0]
    return {
        "rows": n,
        "full_integral_count": dst.numel(),
        "missed": (actual > best * (1 + cfg["even_guard"]) + 1e-18).sum().item(),
        "mean_error_gap_vs_deletion": ((actual - best) / default.clamp_min(1e-100)).mean().item(),
    }


@torch.inference_mode()
def run(args):
    cfg = json.loads(args.config.read_text())
    name = args.model
    info = cfg["models"][name]
    layers = [n - 1 for n in info["diagnostic_layers"]]
    path = args.results / name
    path.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    net, tok = load(name, cfg, args.device)
    summary = {
        "model": name,
        "config": cfg,
        "layers": {},
        "batch": args.batch,
        "command": " ".join(os.sys.argv),
    }

    def weights(i):
        return projections(net.model.layers[i], info["pre_norm"])

    frozen = {}
    for i in layers:
        t = time.monotonic()
        full, even, picks = predictions(weights(i), cfg, i)
        frozen[i] = full, even, picks
        # Persist the complete weight-only candidate table before touching text.
        np.savez_compressed(
            path / f"predictions-{i+1}.npz",
            src=full.src.cpu().numpy(),
            dst=full.dst.cpu().numpy(),
            weight_c=full.coefficient.cpu().numpy(),
            weight_error=full.error.cpu().numpy(),
            even_error=even.error.cpu().numpy(),
            **{k: v.cpu().numpy() for k, v in picks.items()},
        )
        meta = summary["layers"][i + 1] = {
            "seconds_prediction": time.monotonic() - t,
            "screen": _screen(even, full, cfg["even_guard"]),
        }
        meta["audit"] = audit_candidates(weights(i), full, cfg)
        print("frozen", name, i + 1, meta, flush=True)
    validation, summary["diagnostic_sha256"] = inputs(cfg, tok, "validation", args.device)
    train, summary["calibration_sha256"] = inputs(cfg, tok, "train", args.device)
    val = capture(net, layers, validation, args.batch)
    cal = capture(net, layers, train, args.batch)
    for i in layers:
        full, even, picks = frozen[i]
        gate, up, down, gain = weights(i)

        def empirical(h):
            return score_edges(gate, up, down, full.src, full.dst, gain, gram=gram(h.to(args.device)))

        actual = empirical(val[i])
        pred_fixed = (
            actual.kii - 2 * full.coefficient * actual.kij + full.coefficient.square() * actual.kjj
        ) * actual.norm_down2
        results = summary["layers"][i + 1]
        # Compare ranking within each fixed deleted channel. For cosine, higher
        # similarity predicts lower error, so rank its negative.
        g = torch.nn.functional.normalize(gate.float(), dim=-1)
        u = torch.nn.functional.normalize(up.float(), dim=-1)
        q = full.src[:, 0]
        cos = (g[q] @ g.T) * (u[q] @ u.T).abs()
        results["spearman"] = {
            "weight": _spearman(full.error, pred_fixed),
            "even": _spearman(even.error, pred_fixed),
            "cosine": _spearman(-cos.gather(1, full.dst), pred_fixed),
        }
        metrics = results["gain"] = {}
        raw = {}
        for strategy, pick in picks.items():
            metrics[strategy], raw[strategy] = weighted_gain(actual, pick, full.coefficient)
        for n in cfg["calibration"]:
            fit = empirical(cal[i][: n * cfg["sequence_length"]])
            key = "fixed_pair_cal" + str(n)
            metrics[key], raw[key] = weighted_gain(actual, picks["weight"], fit.coefficient)
            key = "selected_cal" + str(n)
            metrics[key], raw[key] = weighted_gain(actual, fit.error.argmin(1), fit.coefficient)
        for key, pick in [
            ("diag_best_c_only", picks["weight"]),
            ("diag_best_pair_and_c", actual.error.argmin(1)),
        ]:
            metrics[key], raw[key] = weighted_gain(actual, pick, actual.coefficient)
        np.savez_compressed(
            path / f"gain-{i+1}.npz",
            actual_error=pred_fixed.cpu().numpy(),
            source_energy=(actual.kii[:, 0] * actual.norm_down2[:, 0]).cpu().numpy(),
            **raw,
        )
        print("actual", name, i + 1, results, flush=True)
    summary["seconds_total"] = time.monotonic() - start
    summary["weight_positive_layers"] = sum(
        (s["gain"]["weight"]["weighted"] or 0) > 0 for s in summary["layers"].values()
    )
    summary["weight_win_layers"] = sum(
        (s["gain"]["weight"]["weighted"] or 0) > max(0, s["gain"]["cosine"]["weighted"] or 0)
        for s in summary["layers"].values()
    )
    if torch.device(args.device).type == "cuda":
        summary["peak_gpu_bytes"] = torch.cuda.max_memory_allocated(args.device)
        summary["device"] = torch.cuda.get_device_name(args.device)
    dump(path / "m1.json", summary)


if __name__ == "__main__":
    parser = arguments(__doc__)
    parser.add_argument("--model", choices=("qwen", "olmo-math", "olmo-code"), default="qwen")
    run(parser.parse_args())
