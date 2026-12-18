"""M0 additional control with PolyPythias 160M, GPT-NeoX parallel residuals and GELU.

The original weight-seed release accidentally continued from Pythia weights.
Only the explicitly corrected release identifies a change of initialization.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from . import stats

PAIRS = {
    "weight": ["pythia-weight-seed1-corrected", "pythia-weight-seed2-corrected"],
    "data": ["pythia-data-seed1", "pythia-data-seed2"],
}
SHUFFLES = 255
# SHA256 LFS object IDs of pytorch_model.bin on each official step143000 branch.
# The two original, non-corrected weight-seed releases are deliberately excluded.
FINAL_SHA256 = {
    "pythia-weight-seed1-corrected": "7cb5470bb402c898483142e7bdae9def6e0905763baafc3e54770440f72cfb8f",
    "pythia-weight-seed2-corrected": "c452d9c7bcf4f8f645686369059524d516f41e542dfadbbf49189475898f612d",
    "pythia-data-seed1": "531fd7cdcc72c920a76f551bd2d44bc898408137ff4ed0cc419bdc488ecca96a",
    "pythia-data-seed2": "ba76e09fe36491939c3a84be3992e651b71add24dbe7450d009ee3b3abc3d26d",
}


def read_inputs(cfg, model_root=Path("data/models"), registry=Path("configs/models.json")):
    """Fail closed if any document is too short, or any model sees different IDs."""
    probes = Path(cfg["probes"])
    digest = hashlib.sha256(probes.read_bytes()).hexdigest()
    if digest != json.loads(probes.with_name("manifest.json").read_text())[probes.name]:
        raise ValueError("diagnostic probe checksum mismatch")
    rows = [json.loads(line) for line in probes.read_text().splitlines()]
    groups = {}
    for i, row in enumerate(rows):
        groups.setdefault(row["domain"] + "_" + row["split"], []).append(i)
    required = {d + "_" + s for d in ("general", "math", "code") for s in ("discovery", "replication")}
    if groups.keys() != required or any(len(v) != cfg["documents_per_split"] for v in groups.values()):
        raise ValueError("unexpected diagnostic splits")
    if len({r["id"] for r in rows}) != len(rows) or len({r["text"] for r in rows}) != len(rows):
        raise ValueError("repeated diagnostic document")
    registry = json.loads(registry.read_text())
    token_ids, vocab, sources = None, None, {}
    for pair, names in PAIRS.items():
        pair_signature = None
        for name in names:
            folder = model_root / name
            source = json.loads((folder / "source.json").read_text())
            expected = "EleutherAI/" + name.replace("pythia-", "pythia-160m-")
            if source["repo"] != expected or [expected, source["revision"]] != registry[name]:
                raise ValueError(f"unverified model revision for {name}")
            with (folder / "pytorch_model.bin").open("rb") as f:
                sha256 = hashlib.file_digest(f, "sha256").hexdigest()
            if sha256 != FINAL_SHA256[name]:
                raise ValueError(f"not the official step143000 checkpoint: {name}")
            if pair == "weight":
                ckpt = json.loads((folder / "checkpoint-manifest.json").read_text())
                trajectory = name.removeprefix("pythia-").removesuffix("-corrected")
                if ckpt["step"] != 143000 or ckpt["trajectory"] != "corrected-" + trajectory:
                    raise ValueError("expected a corrected initialization at the final training step")
            config = json.loads((folder / "config.json").read_text())
            tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
            signature = (config, tokenizer.to_str(), (folder / "special_tokens_map.json").read_text())
            if pair_signature is not None and signature != pair_signature:
                raise ValueError(f"inconsistent architecture or tokenizer within {pair}")
            pair_signature = signature
            if vocab is not None and vocab != tokenizer.get_vocab():
                raise ValueError("vocabulary mismatch")
            vocab = tokenizer.get_vocab()
            tokens = [
                x.ids for x in tokenizer.encode_batch([r["text"] for r in rows], add_special_tokens=False)
            ]
            short = [r["id"] for r, x in zip(rows, tokens) if len(x) < cfg["length"]]
            if short:
                raise ValueError(f"short probes in {name}, padding disabled: {short}")
            ids = torch.tensor([t[: cfg["length"]] for t in tokens], dtype=torch.long)
            if token_ids is not None and not torch.equal(ids, token_ids):
                raise ValueError(f"divergent diagnostic IDs at {name}")
            token_ids = ids
            sources[name] = {
                "repo": expected,
                "revision": source["revision"],
                "config": config,
                "step": 143000,
                "sha256": sha256,
                "min_length": min(map(len, tokens)),
                "tokenizer_sha256": hashlib.sha256((folder / "tokenizer.json").read_bytes()).hexdigest(),
            }
    info = {
        "probe_sha256": digest,
        "documents": [r["id"] for r in rows],
        "groups": groups,
        "sources": sources,
        "positions": token_ids.numel(),
        "token_id_sha256": hashlib.sha256(token_ids.numpy().tobytes()).hexdigest(),
    }
    return token_ids, groups, info


def load_model(path):
    from transformers import AutoModelForCausalLM

    model, info = AutoModelForCausalLM.from_pretrained(
        path,
        local_files_only=True,
        trust_remote_code=False,
        weights_only=True,
        dtype=torch.float32,
        attn_implementation="sdpa",
        output_loading_info=True,
    )
    if info["missing_keys"] or info["mismatched_keys"] or info["error_msgs"]:
        raise ValueError(f"incomplete checkpoint {path}: {info}")
    # Old exports also stored the causal masks and the derived rotary frequencies.
    unexpected = [
        k
        for k in info["unexpected_keys"]
        if not k.endswith((".attention.bias", ".attention.masked_bias", ".rotary_emb.inv_freq"))
    ]
    if unexpected:
        raise ValueError(f"unexpected tensors: {unexpected}")
    if model.config.hidden_act not in {"gelu", "gelu_new"} or not model.config.use_parallel_residual:
        raise ValueError("requires a GELU GPT-NeoX with parallel residual branches")
    return model.eval()


def projections(layer, heads):
    # GPT-NeoX stores Q,K,V consecutively *within each head*.
    fused = layer.attention.query_key_value.weight
    qkv = fused.view(heads, 3, -1, fused.size(1)).unbind(dim=1)
    return {
        **{k: w.reshape(-1, fused.size(1)) for k, w in zip("qkv", qkv)},
        "o": layer.attention.dense.weight,
        "up": layer.mlp.dense_h_to_4h.weight,
        "down": layer.mlp.dense_4h_to_h.weight,
    }


def weight_pair(a, b, cfg):
    out = stats.pair_stats(a, b, None, cfg)
    for dim, label in ((1, "row"), (0, "column")):
        ea, eb = a.float().square().sum(dim), b.float().square().sum(dim)
        out[label + "_overlap"] = stats.overlap(ea, eb)
        out[label + "_rho"] = stats.rho(ea, eb)
    return out


def prediction(layer, seed, order):
    """Gaussian approximation in the mean-free subspace before LayerNorm affine gain."""
    up = layer.mlp.dense_h_to_4h
    ln = layer.post_attention_layernorm
    act = layer.mlp.act
    d = up.in_features
    w = up.weight.double() * ln.weight.double()
    w = (w - w.mean(1, keepdim=True)) * math.sqrt(d / (d - 1))
    mu = up.weight.double() @ ln.bias.double() + up.bias.double()
    norm = w.norm(dim=1)
    unit = F.normalize(w)
    rng = torch.Generator(device=w.device).manual_seed(seed)
    anchors = torch.randperm(len(w), generator=rng, device=w.device)[:256]
    scores = unit[anchors] @ unit.T
    scores[torch.arange(len(anchors), device=w.device), anchors] = -torch.inf
    j = scores.topk(16, dim=1).indices.flatten()
    i = anchors.repeat_interleave(16)
    r = (unit[i] * unit[j]).sum(1).clamp(-1, 1)
    nodes, weights = np.polynomial.hermite_e.hermegauss(order)
    z = torch.as_tensor(nodes, device=w.device)
    p = torch.as_tensor(weights / math.sqrt(2 * math.pi), device=w.device)
    f = act(mu[:, None] + norm[:, None] * z)
    # Integrate over one common axis and one orthogonal axis, including bias.
    other = r[:, None, None] * z[:, None] + (1 - r.square()).sqrt()[:, None, None] * z[None, :]
    fj = act(mu[j, None, None] + norm[j, None, None] * other)
    return {
        "i": i,
        "j": j,
        "k": f.square() @ p,
        "ij": ((f[i] * p) * (fj @ p)).sum(-1),
        "magnitude": up.weight.norm(dim=1),
    }


def baselines(hidden, pred, seed):
    """Energy and nearest-neighbour controls on the same 16 candidates per anchor."""
    flat = hidden.flatten(0, 1).float()
    rng = torch.Generator(device=flat.device).manual_seed(seed)
    energy = flat.square().mean(0)
    random_order = torch.randperm(len(energy), device=flat.device, generator=rng).float()
    observed = (flat[:, pred["i"]] * flat[:, pred["j"]]).mean(0).view(-1, 16)
    # Candidates were enumerated in descending order of directional cosine.
    return {
        "norm_overlap": stats.overlap(pred["magnitude"], energy),
        "random_rho": stats.rho(random_order, energy),
        "random_overlap": stats.overlap(random_order, energy),
        "cosine_nearest": float((observed.abs().argmax(1) == 0).float().mean()),
    }


def capture(model, ids):
    """The attention and FFN pre-norm inputs both equal the residual in this architecture."""
    captures, hooks = [], []
    for layer in model.gpt_neox.layers:
        saved = {}
        captures.append(saved)
        modules = {
            "residual": layer,
            "attn_norm": layer.input_layernorm,
            "heads": layer.attention.dense,
            "ffn": layer.mlp,
            "hidden": layer.mlp.dense_4h_to_h,
        }
        for key, module in modules.items():

            def save(mod, args, out, item=saved, key=key):
                item[key] = (out if key == "attn_norm" else args[0]).detach().cpu()
                if key == "ffn":
                    item["ffn_out"] = out.detach().cpu()

            hooks.append(module.register_forward_hook(save))
    try:
        model.gpt_neox(input_ids=ids, use_cache=False)
    finally:
        for hook in hooks:
            hook.remove()
    return captures


def permutation_reference(x, y, seed, repeats=SHUFFLES):
    """Conditional null for median channel correlation on these exact documents."""

    def standardized(t):
        z = t.flatten(0, 1).float()
        z = z - z.mean(0)
        return F.normalize(z, dim=0), z.norm(dim=0) > 1e-10

    a, va = standardized(x)
    b, vb = standardized(y)
    corr = a.T @ b
    n = a.shape[-1]
    rng = torch.Generator(device=x.device).manual_seed(seed)
    perm = torch.rand((repeats, n), device=x.device, generator=rng).argsort(dim=1)
    null = corr[torch.arange(n, device=x.device), perm]
    null = null.masked_fill(~(va & vb[perm]), torch.nan).nanmedian(dim=1).values
    observed = corr.diagonal()[va & vb]
    if not len(observed) or not torch.isfinite(null).all():
        raise ValueError("degenerate activation control")
    q = torch.quantile(null, null.new_tensor([0.025, 0.5, 0.975]))
    return {
        "shuffle_q025": float(q[0]),
        "shuffle_median": float(q[1]),
        "shuffle_q975": float(q[2]),
        "active_pairs": len(observed),
        "shuffle_upper_tail": (1 + int((null >= observed.median()).sum())) / (repeats + 1),
    }


def repeat_control(model, ids, seed):
    """Permute entire GELU channels including biases. GELU has no free sign/scale symmetry."""
    x = ids[:1, :24]
    ref = model(x, use_cache=False).logits
    repeat = model(x, use_cache=False).logits
    layer = model.gpt_neox.layers[0]
    up, down = layer.mlp.dense_h_to_4h, layer.mlp.dense_4h_to_h
    gen = torch.Generator(device=x.device).manual_seed(seed)
    p = torch.randperm(up.out_features, generator=gen, device=x.device)
    params = (up.weight, up.bias, down.weight)
    saved = [t.clone() for t in params]
    try:
        up.weight.copy_(saved[0][p])
        up.bias.copy_(saved[1][p])
        down.weight.copy_(saved[2][:, p])
        permuted = model(x, use_cache=False).logits
    finally:
        for param, original in zip(params, saved):
            param.copy_(original)
    return {
        "repeat_rel": stats.relerr(repeat, ref),
        "permutation_rel": stats.relerr(permuted, ref),
        "permutation_top1": float((permuted.argmax(-1) == ref.argmax(-1)).float().mean()),
    }


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        for row in rows:
            writer.writerow({k: f"{v:.8g}" if isinstance(v, float) else v for k, v in row.items()})


def alignment_chart(path, weights, activations):
    """Chinese SVG from replication rows only. The two runs in a pair never mix."""
    navy, muted, grid = "#102e42", "#486476", "#dae4e8"
    colors = {"weight": "#2657bd", "data": "#00796d"}
    depth = max(r["layer"] for r in weights)
    title = "PolyPythias 160M　改变权重初始化和训练数据顺序的两组对照"
    doc = [
        (
            '<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="860" viewBox="0 0 1100 860" '
            'role="img" font-family="Noto Sans CJK SC, Microsoft YaHei, sans-serif">'
        ),
        f"<title>{title}</title>",
        '<rect width="1100" height="860" fill="white"/>',
    ]

    def text(x, y, s, size=13, color=muted, weight=400, anchor="start"):
        doc.append(
            f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" font-weight="{weight}" '
            f'text-anchor="{anchor}">{s}</text>'
        )

    def line(x1, y1, x2, y2, color, width=1, dash="none"):
        doc.append(
            f'<path d="M{x1:.1f} {y1:.1f}L{x2:.1f} {y2:.1f}" stroke="{color}" '
            f'stroke-dasharray="{dash}" stroke-width="{width}"/>'
        )

    def panel(x, y, label, key, percentage=True, chance=False):
        text(x - 45, y - 23, label, 17, navy, 600)
        series = {}
        for pair in PAIRS:
            values = []
            for layer in range(1, depth + 1):
                up = next(
                    r
                    for r in weights
                    if r["projection"] == "up" and r["layer"] == layer and r["pair"] == pair
                )
                rows = [
                    r
                    for r in activations
                    if r["layer"] == layer and r["pair"] == pair and r["split"] == "replication"
                ]
                if key == "std":
                    v = abs(up["std_b"] / up["std_a"] - 1)
                elif key == "cosine":
                    v = up["cosine"]
                elif key == "rms":
                    v = np.median([abs(r["rms_b"] / r["rms_a"] - 1) for r in rows])
                else:
                    v = np.median([r[key] for r in rows])
                values.append(float(v) * (100 if percentage else 1))
            series[pair] = values
        peak = max(map(max, series.values()))
        if percentage:
            unit = max(0.25, 10 ** math.floor(math.log10(max(peak, 0.1) / 4)))
            low, high = 0, max(1, 2 * unit * math.ceil(peak / (2 * unit)))
            ticks = np.linspace(low, high, 5)
        else:
            high = max(0.1, math.ceil(10 * peak) / 10)
            low = min(-high / 16, min(map(min, series.values())))
            ticks = np.linspace(0, high, 5)
        width, height = 425, 132

        def X(i):
            return x + width * (i - 1) / (depth - 1)

        def Y(v):
            return y + height * (high - v) / (high - low)

        for t in ticks:
            value = f"{t:g}%" if percentage else f"{t:.2f}"
            line(x, Y(t), x + width, Y(t), grid)
            text(x - 10, round(Y(t)) + 4, value, 12, anchor="end")
        for i in sorted({1, max(depth // 4, 1), depth // 2, 3 * depth // 4, depth}):
            text(round(X(i)), y + height + 21, i, 12, anchor="middle")
        text(x + width + 17, y + height + 21, "层", 12)
        for pair, values in series.items():
            points = " ".join(f"{X(i):.1f},{Y(v):.1f}" for i, v in enumerate(values, 1))
            doc.append(
                f'<polyline points="{points}" fill="none" stroke="{colors[pair]}" stroke-width="2.5"/>'
            )
            for i, v in enumerate(values, 1):
                doc.append(f'<circle cx="{X(i):.1f}" cy="{Y(v):.1f}" r="2.9" fill="{colors[pair]}"/>')
        if chance:
            chance_y = Y(100 * 31 / 3072)
            line(x, chance_y, x + width, chance_y, "#bd560f", 1.5, "5 5")

    text(36, 46, title, 25, navy, 600)
    text(
        36,
        77,
        "两组各自比较种子 1 和 2 的最终检查点。激活曲线取通用、数学、代码三个复核组的中位数，每组 8 篇，每篇 128 个位置。",
        15,
    )
    for x, pair, label in [
        (47, "weight", "改变初始化，固定数据顺序"),
        (330, "data", "固定初始化，改变数据顺序"),
    ]:
        line(x, 107, x + 28, 107, colors[pair], 3)
        text(x + 37, 112, label, 14)
    line(615, 107, 643, 107, "#bd560f", 1.5, "5 5")
    text(652, 112, "高能通道随机重合率的期望值（约 1.01%）", 14)
    panel(92, 174, "FFN 上投影权重标准差的相对差异", "std")
    panel(620, 174, "FFN 上投影权重展平后的余弦相似度", "cosine", False)
    panel(92, 391, "GELU 激活均方根的相对差异", "rms")
    panel(620, 391, "同编号 GELU 通道的相关系数中位数", "gelu_corr", False)
    panel(92, 608, "前 1% 高能 GELU 通道的重合率", "top1_overlap", chance=True)
    panel(620, 608, "共用种子 1 的 FFN 输入后，输出的相对差异", "shared_a_relative")
    text(
        36,
        807,
        "相对差异以种子 1 的统计量或输出范数为分母。前 1% 取 3,072 个通道中平均平方激活最高的 31 个。",
        14,
    )
    text(
        36, 833, "两组均为 143,000 步。初始化组采用官方修正版，使用近似 GELU，数据顺序组使用精确 GELU。", 14
    )
    path.write_text("\n".join(doc + ["</svg>"]) + "\n")


def report(root, reports):
    weights, activations, predictions = [], [], []
    for pair in PAIRS:
        for path in sorted((root / pair).glob("layer-*.json")):
            layer = json.loads(path.read_text())
            index = layer["index"]
            for name, w in layer["weights"].items():
                a, b = w["a"], w["b"]
                weights.append(
                    {
                        "pair": pair,
                        "layer": index,
                        "projection": name,
                        "cosine": w["cosine"],
                        "std_a": a["std"],
                        "std_b": b["std"],
                        "top16_a": a["top16_energy_estimate"],
                        "top16_b": b["top16_energy_estimate"],
                        "row_overlap": w["row_overlap"],
                        "column_overlap": w["column_overlap"],
                        "row_rho": w["row_rho"],
                        "column_rho": w["column_rho"],
                    }
                )
            for group, metrics in layer.get("activation", {}).items():
                domain, split = group.split("_")
                base = {"pair": pair, "layer": index, "domain": domain, "split": split}
                h, ffn = metrics["hidden"], metrics["ffn"]
                a, b = h["a"], h["b"]
                delta, low, high = h["rms_delta_b_a_ci"]
                activations.append(
                    dict(
                        **base,
                        gelu_corr=h["channel_corr"],
                        shuffled=h["shuffled_corr"],
                        shuffle_q025=h["shuffle_q025"],
                        shuffle_median=h["shuffle_median"],
                        shuffle_q975=h["shuffle_q975"],
                        active_pairs=h["active_pairs"],
                        top1_overlap=h["top_overlap"],
                        rms_a=a["rms"],
                        rms_b=b["rms"],
                        top1_energy_a=a["top1_energy"],
                        top1_energy_b=b["top1_energy"],
                        rms_delta=delta,
                        ci_low=low,
                        ci_high=high,
                        doc_rms_sd_a=h["natural_rms_variation_a"],
                        residual_corr=metrics["residual"]["channel_corr"],
                        head_channel_corr=metrics["heads"]["channel_corr"],
                        ffn_out_corr=metrics["ffn_out"]["channel_corr"],
                        own_relative=metrics["ffn_out"]["relative"],
                        shared_a_relative=ffn["shared_a_raw"],
                        shared_b_relative=ffn["shared_b_raw"],
                    )
                )
                for member in ("a", "b"):
                    if "energy_rho" in h[member]:
                        predictions.append(
                            dict(
                                **base,
                                member=member,
                                **{
                                    k: h[member][k]
                                    for k in (
                                        "energy_rho",
                                        "norm_rho",
                                        "random_rho",
                                        "energy_overlap",
                                        "norm_overlap",
                                        "random_overlap",
                                        "second_moment_rho",
                                        "energy_relative",
                                        "cross_relative",
                                        "nearest_overlap",
                                        "cosine_nearest",
                                    )
                                },
                            )
                        )
    reports.mkdir(exist_ok=True, parents=True)
    write_csv(reports / "pythia_weights.csv", weights)
    write_csv(reports / "pythia_activations.csv", activations)
    write_csv(reports / "pythia_predictions.csv", predictions)
    summary = []
    keys = {(x["pair"], x["domain"], x["split"]) for x in activations}
    if len({x["domain"] for x in activations}) > 1:
        keys.update({(x["pair"], "all", x["split"]) for x in activations})
    for pair, domain, split in sorted(keys):
        group = [
            x
            for x in activations
            if x["pair"] == pair and x["split"] == split and domain in {"all", x["domain"]}
        ]
        medians = {
            name: float(np.median([x[name] for x in group]))
            for name in (
                "gelu_corr",
                "shuffle_median",
                "top1_overlap",
                "top1_energy_a",
                "top1_energy_b",
                "own_relative",
                "shared_a_relative",
                "shared_b_relative",
            )
        }
        summary.append(
            dict(
                pair=pair,
                domain=domain,
                split=split,
                layer_domain_cells=len(group),
                **medians,
                mean_top1_overlap=float(np.mean([x["top1_overlap"] for x in group])),
                median_abs_rms_drift=float(np.median([abs(x["rms_b"] / x["rms_a"] - 1) for x in group])),
                cells_above_shuffle=sum(x["gelu_corr"] > x["shuffle_q975"] for x in group),
                cells_below_shuffle=sum(x["gelu_corr"] < x["shuffle_q025"] for x in group),
                cells_rms_ci_excludes_zero=sum(x["ci_low"] * x["ci_high"] > 0 for x in group),
            )
        )
    write_csv(reports / "pythia_summary.csv", summary)
    alignment_chart(reports / "pythia_alignment.svg", weights, activations)


@torch.inference_mode()
def run(device, root, reports, config="configs/stats.json"):
    start = time.monotonic()
    device = torch.device(device)
    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.cuda.reset_peak_memory_stats(device)
    cfg = json.loads(Path(config).read_text())
    torch.set_num_threads(6)
    torch.manual_seed(cfg["seed"])
    torch.backends.cuda.matmul.allow_tf32 = False
    ids, groups, meta = read_inputs(cfg)
    meta.update(
        config=cfg,
        pairs=PAIRS,
        controls={},
        quadrature_check={},
        dtype="float32",
        torch_version=torch.__version__,
        hidden_permutations=SHUFFLES,
    )
    ids = ids.to(device)
    root.mkdir(parents=True, exist_ok=True)
    for pair, names in PAIRS.items():
        rng = np.random.default_rng(cfg["seed"])
        folder = root / pair
        folder.mkdir(exist_ok=True)
        models = [load_model(Path("data/models") / n).to(device) for n in names]
        heads = models[0].config.num_attention_heads
        depth = len(models[0].gpt_neox.layers)
        layers = list(zip(*(m.gpt_neox.layers for m in models)))
        emb = {
            "embedding": [m.gpt_neox.embed_in.weight for m in models],
            "lm_head": [m.embed_out.weight for m in models],
        }
        stats.save_json(
            folder / "layer-00.json",
            {"index": 0, "weights": {key: weight_pair(*values, cfg["svd"]) for key, values in emb.items()}},
        )
        weight_records, predictions = {}, {}
        meta["quadrature_check"][pair] = {}
        for i, mods in enumerate(layers, 1):
            a, b = [projections(m, heads) for m in mods]
            weight_records[i] = {key: weight_pair(a[key], b[key], cfg["svd"]) for key in a}
            if i in {1, depth // 2, depth}:
                predictions[i] = [prediction(m, cfg["seed"] + i, cfg["quadrature"]) for m in mods]
                checks = []
                for m, pred in zip(mods, predictions[i]):
                    ref = prediction(m, cfg["seed"] + i, 2 * cfg["quadrature"])
                    checks.append({k: stats.relerr(pred[k], ref[k]) for k in ("k", "ij")})
                meta["quadrature_check"][pair][i] = checks
        print(pair, "weights and predictions complete", flush=True)
        controls = [repeat_control(m, ids, cfg["seed"]) for m in models]
        if (
            max(max(c["repeat_rel"], c["permutation_rel"]) for c in controls)
            > cfg["relative_fp32_mlp_tolerance"]
        ):
            raise ValueError(f"numerical control failed: {controls}")
        meta["controls"][pair] = controls
        captured = [capture(m, ids) for m in models]
        for i, mods in enumerate(layers, 1):
            observations = stats.changes_by_group(
                [c[i - 1] for c in captured],
                groups,
                heads,
                device,
                rng,
                cfg["bootstrap"],
                predictions.get(i),
                mods,
            )
            for group_index, (group, idx) in enumerate(groups.items()):
                h = [c[i - 1]["hidden"][idx].to(device) for c in captured]
                seed = cfg["seed"] + i * len(groups) + group_index
                observations[group]["hidden"].update(permutation_reference(*h, seed))
                if i in predictions:
                    for member, x, pred in zip(("a", "b"), h, predictions[i]):
                        observations[group]["hidden"][member].update(baselines(x, pred, seed))
            stats.save_json(
                folder / f"layer-{i:02}.json",
                {"index": i, "weights": weight_records[i], "activation": observations},
            )
            print(pair, "layer", i, "elapsed", round(time.monotonic() - start, 1), flush=True)
        del models, captured, layers, mods, predictions, emb, a, b
    if device.type == "cuda":
        meta["peak_bytes"] = torch.cuda.max_memory_allocated(device)
    meta["wall_seconds"] = time.monotonic() - start
    stats.save_json(root / "meta.json", meta)
    report(root, reports)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:5")
    parser.add_argument("--output", type=Path, default=Path("results/m0/pythia"))
    parser.add_argument("--reports", type=Path, default=Path("reports"))
    args = parser.parse_args()
    run(args.device, args.output, args.reports)
