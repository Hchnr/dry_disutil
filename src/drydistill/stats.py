"""M0: compare matching checkpoints under identical inputs, keeping probes out of construction."""

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
import torch
import torch.nn.functional as F

from .kernel import diagonal, pair_moments


def percentile(x):
    return [
        round(v, 9)
        for v in torch.quantile(x.float(), x.new_tensor([0.5, 0.95, 0.99], dtype=torch.float32)).tolist()
    ]


def relerr(x, ref):
    return float((x.float() - ref.float()).norm() / ref.float().norm().clamp_min(1e-20))


def correlation(x, y):
    a = x.flatten(0, -2).float()
    b = y.flatten(0, -2).float()
    a = a - a.mean(0)
    b = b - b.mean(0)
    ok = (a.norm(dim=0) > 1e-10) & (b.norm(dim=0) > 1e-10)
    return F.cosine_similarity(a[:, ok], b[:, ok], dim=0) if ok.any() else a.new_zeros(1)


def overlap(a, b):
    n = max(1, math.ceil(len(a) * 0.01))
    return float(torch.isin(a.topk(n).indices, b.topk(n).indices).float().mean())


def rho(a, b):
    a, b = a.to(torch.float64).cpu().numpy(), b.to(torch.float64).cpu().numpy()
    if np.ptp(a) == 0 or np.ptp(b) == 0:
        return None
    return float(spearmanr(a, b).statistic)


def sensitivity(x):
    """Compare empirical scale and asymmetry of marginals, never use them to choose weights."""
    z = x.float().flatten(0, 1)
    e = z.square().mean(0)
    rms = z.square().mean().sqrt().clamp_min(1e-20)
    return dict(
        mean=float(z.mean()),
        rms=float(rms),
        abs_quantiles=percentile(z.abs().flatten()),
        top1_energy=float(e.topk(math.ceil(e.numel() * 0.01)).values.sum() / e.sum().clamp_min(1e-20)),
        mean_abs_bias=float(z.mean(0).abs().mean() / rms),
        p95_over_median_energy=float(e.quantile(0.95) / e.median().clamp_min(1e-20)),
        positive=float((z > 0).float().mean()),
    )


def paired_interval(a, b, draws):
    diff = np.array(a) - np.array(b)
    boot = diff[draws].mean(-1)
    return [float(diff.mean()), *np.percentile(boot, [2.5, 97.5]).tolist()]


def repeat_control(mlp, x, seed):
    """The three axes of a SwiGLU channel must be permuted together."""
    g, u, d = (p.weight.float() for p in (mlp.gate_proj, mlp.up_proj, mlp.down_proj))
    x = x[:1, :16].float()
    n = g.shape[0]
    p = torch.randperm(n, device=g.device, generator=torch.Generator(device=g.device).manual_seed(seed))
    scale = (torch.arange(n, device=g.device) % 2 * 2 - 1) * 2.0 ** (torch.arange(n, device=g.device) % 5 - 2)
    h = F.silu(x @ g.T) * (x @ u.T)
    h2 = F.silu(x @ g[p].T) * (x @ (u[p] * scale[:, None]).T)
    ref = h @ d.T
    new = h2 @ (d[:, p] / scale).T
    # Duplicate a channel, split its output weight, and fold by the known inverse map.
    expanded = torch.cat([h, h[..., :1]], -1)
    down = torch.cat([d, d[:, :1] / 2], 1)
    down[:, 0] /= 2
    restored = down[:, :n].clone()
    restored[:, 0] += down[:, -1]
    # Undo the signed scale from the factors, recover indices from gate directions alone.
    gmatch = (F.normalize(g) @ F.normalize(g[p]).T).argmax(1)
    hi = (h2 / scale)[:, :, gmatch]
    return dict(
        permuted_relative=relerr(new, ref),
        expanded_relative=relerr(expanded @ down.T, ref),
        restored_relative=relerr(h @ restored.T, ref),
        auto_match_rate=float((p[gmatch] == torch.arange(n, device=p.device)).float().mean()),
        matched_activation_relative=relerr(hi, h),
        permuted_channel_median=float(correlation(h, h2).median()),
    )


def weight_metrics(w, cfg):
    w = w.float()
    e = w.square().sum()
    ans = dict(
        mean=float(w.mean()),
        std=float(w.std()),
        row_norm=percentile(w.norm(dim=1)),
        col_norm=percentile(w.norm(dim=0)),
    )
    if e > 0:
        q = min(cfg["q"], *w.shape)
        _, s, _ = torch.svd_lowrank(w, q=q, niter=cfg["niter"])
        ans["top16_energy_estimate"] = float(s[: cfg["energy_rank"]].square().sum() / e)
    return ans


def pair_stats(a, b, base, cfg):
    def stat(x):
        return weight_metrics(x, cfg)

    result = {
        "a": stat(a),
        "b": stat(b),
        "relative_change": relerr(b, a),
        "cosine": float(F.cosine_similarity(a.float().flatten(), b.float().flatten(), dim=0)),
    }
    if base is not None:
        xa = a.float() - base.float()
        xb = b.float() - base.float()
        result["delta_a"] = stat(xa)
        result["delta_b"] = stat(xb)
        if xa.norm() * xb.norm() > 0:
            result["delta_cosine"] = float(F.cosine_similarity(xa.flatten(), xb.flatten(), dim=0))
    return result


def prediction(layer, mask_pre, device, seed, order):
    gate = layer.mlp.gate_proj.weight.to(device).float()
    up = layer.mlp.up_proj.weight.to(device).float()
    if mask_pre:
        gain = layer.post_attention_layernorm.weight.to(device).float()
        gate *= gain
        up *= gain
    i = torch.randperm(len(gate), device=device, generator=torch.Generator(device=device).manual_seed(seed))[
        :256
    ]
    normed = F.normalize(gate)
    scores = (normed[i] @ normed.T) * (F.normalize(up[i]) @ F.normalize(up).T).abs()
    scores[torch.arange(len(i)), i] = -torch.inf
    j = scores.topk(16).indices.flatten()
    i = i.repeat_interleave(16)
    k = diagonal(gate, up, order=order)
    _, _, cross = pair_moments(gate[i], up[i], gate[j], up[j], order=order)
    return dict(i=i, j=j, k=k, ij=cross, magnitude=gate.norm(dim=-1) * up.norm(dim=-1))


def diagnostic(h, pred):
    h = h.flatten(0, 1).float()
    e = h.square().mean(0)
    i, j = pred["i"], pred["j"]
    observed = (h[:, i] * h[:, j]).mean(0)
    pred_ij, obs_ij = pred["ij"].reshape(-1, 16), observed.reshape(-1, 16)
    return dict(
        energy_rho=rho(pred["k"], e),
        norm_rho=rho(pred["magnitude"], e),
        energy_overlap=overlap(pred["k"], e),
        second_moment_rho=rho(pred["ij"], observed),
        energy_relative=relerr(pred["k"], e),
        cross_relative=relerr(pred["ij"], observed),
        nearest_overlap=float((pred_ij.abs().argmax(1) == obs_ij.abs().argmax(1)).float().mean()),
    )


def collect(model, ids, device):
    model.to(device)
    events = []
    hooks = []
    for layer in model.model.layers:
        capture = {}
        events.append(capture)
        for name, mod in (
            ("norm", layer.post_attention_layernorm),
            ("heads", layer.self_attn.o_proj),
            ("residual", layer),
            ("hidden", layer.mlp.down_proj),
            ("ffn", layer.mlp),
        ):

            def save(module, inputs, out, storage=capture, key=name):
                storage[key] = inputs[0].detach().cpu()
                if key in ("norm", "ffn"):
                    storage[key + "_out"] = out.detach().cpu()

            hooks.append(mod.register_forward_hook(save))
        if hasattr(layer, "post_feedforward_layernorm"):

            def save_post(module, inputs, out, storage=capture):
                storage["post_ffn"] = out.detach().cpu()

            hooks.append(layer.post_feedforward_layernorm.register_forward_hook(save_post))
    model.model(input_ids=ids.to(device), use_cache=False)
    for item in hooks:
        item.remove()
    model.to("cpu")
    torch.cuda.empty_cache()
    return events


def output(mlp, x, post):
    y = mlp(x)
    return y, post(y) if post else y


def group_summary(a, b, perm, draws):
    out = {"a": sensitivity(a), "b": sensitivity(b)}
    aa, bb = a.float(), b.float()
    ei, ej = aa.square().mean((0, 1)), bb.square().mean((0, 1))
    out.update(
        channel_corr=float(correlation(a, b).median()),
        shuffled_corr=float(correlation(a, b[..., perm]).median()),
        top_overlap=overlap(ei, ej),
        relative=relerr(b, a),
    )
    ra = aa.square().mean((1, 2)).sqrt().cpu().numpy()
    rb = bb.square().mean((1, 2)).sqrt().cpu().numpy()
    out["doc_rms_a"] = ra.tolist()
    out["doc_rms_b"] = rb.tolist()
    out["rms_delta_b_a_ci"] = paired_interval(rb, ra, draws)
    out["natural_rms_variation_a"] = float(np.std(ra, ddof=1))
    return out


def save_json(path, x):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(x, ensure_ascii=False, allow_nan=False, indent=2))
    temp.replace(path)


def input_manifest(names, cfg):
    from tokenizers import Tokenizer

    tokenizers = [Tokenizer.from_file(f"data/models/{n}/tokenizer.json") for n in names[:2]]
    configs = [json.loads(Path(f"data/models/{n}/config.json").read_text()) for n in names[:2]]
    keys = [
        "vocab_size",
        "hidden_size",
        "model_type",
        "hidden_act",
        "intermediate_size",
        "num_hidden_layers",
        "num_attention_heads",
        "num_key_value_heads",
        "rope_theta",
        "rope_scaling",
        "layer_types",
        "rms_norm_eps",
        "tie_word_embeddings",
        "use_sliding_window",
    ]
    if any(configs[0].get(k) != configs[1].get(k) for k in keys):
        raise ValueError("mismatched architectures")
    if tokenizers[0].get_vocab() != tokenizers[1].get_vocab():
        raise ValueError("mismatched vocab")
    rows = [json.loads(s) for s in Path(cfg["probes"]).read_text().splitlines()]
    ids = torch.tensor(
        [
            [t.encode(r["text"], add_special_tokens=False).ids[: cfg["length"]] for r in rows]
            for t in tokenizers
        ]
    )
    assert ids[0].equal(ids[1]) and ids.shape[-1] == cfg["length"]
    groups = {}
    for i, r in enumerate(rows):
        groups.setdefault(r["domain"] + "_" + r["split"], []).append(i)
    assert len(groups) == 6 and all(len(v) == cfg["documents_per_split"] for v in groups.values())
    return (
        ids[0],
        groups,
        dict(
            models=names,
            token_id_sha256=hashlib.sha256(ids[0].numpy().tobytes()).hexdigest(),
            eos=[c["eos_token_id"] for c in configs],
            documents=[r["id"] for r in rows],
            groups=groups,
        ),
    )


def compare_inputs(layer_a, layer_b, xa, xb):
    a_post = getattr(layer_a, "post_feedforward_layernorm", None)
    b_post = getattr(layer_b, "post_feedforward_layernorm", None)
    rec = {}
    for name, x in zip(("a", "b"), (xa, xb)):
        a = output(layer_a.mlp, x, a_post)
        b = output(layer_b.mlp, x, b_post)
        rec["shared_" + name + "_raw"] = relerr(b[0], a[0])
        if a_post is not None:
            rec["shared_" + name + "_post"] = relerr(b[1], a[1])
    return rec


def load_model(name):
    from transformers import AutoModelForCausalLM

    return AutoModelForCausalLM.from_pretrained(
        f"data/models/{name}", dtype=torch.bfloat16, local_files_only=True, attn_implementation="sdpa"
    ).eval()


def check_reload(model, ids, device, name):
    """Save once, independently reload and compare logits; executable for both families."""
    from transformers import AutoModelForCausalLM
    from tempfile import TemporaryDirectory
    import gc

    ids = ids[:1, :24].to(device)
    model.to(device)
    ref = model(ids, use_cache=False).logits.cpu()
    repeated = model(ids, use_cache=False).logits.cpu()
    layer = model.model.layers[0]
    # Keep the complete FFN permutation exactly representable in BF16.
    w = [l.weight for l in (layer.mlp.gate_proj, layer.mlp.up_proj, layer.mlp.down_proj)]
    p = torch.arange(w[0].size(0) - 1, -1, -1, device=device)
    scale = torch.where(p % 2 == 0, -0.5, 2).to(w[0].dtype)
    saved = [m.clone() for m in w]
    try:
        w[0].copy_(saved[0][p])
        w[1].copy_(saved[1][p] * scale[:, None])
        w[2].copy_(saved[2][:, p] / scale)
        permuted = model(ids, use_cache=False).logits.cpu()
    finally:
        for m, original in zip(w, saved):
            m.copy_(original)
    del w, saved
    model.cpu()
    gc.collect()
    torch.cuda.empty_cache()
    with TemporaryDirectory(prefix="dry-check-") as tmp:
        model.save_pretrained(tmp)
        reloaded = (
            AutoModelForCausalLM.from_pretrained(tmp, dtype=torch.bfloat16, attn_implementation="sdpa")
            .eval()
            .to(device)
        )
        probe = reloaded(ids, use_cache=False).logits.cpu()
        np1, np2 = (sum(p.numel() for p in m.parameters()) for m in (model, reloaded))
        assert np1 == np2
        del reloaded
    return dict(
        checkpoint=name,
        parameters=np1,
        repeat_rel=relerr(repeated, ref),
        reload_rel=relerr(probe, ref),
        permutation_rel=relerr(permuted, ref),
        permutation_top1=float((permuted.argmax(-1) == ref.argmax(-1)).float().mean()),
    )


def get_weight_pairs(mods):
    for path in [
        "self_attn.q_proj",
        "self_attn.k_proj",
        "self_attn.v_proj",
        "self_attn.o_proj",
        "mlp.gate_proj",
        "mlp.up_proj",
        "mlp.down_proj",
    ]:
        yield path, [m.get_submodule(path).weight for m in mods]


def changes_by_group(captures, groups, nheads, device, rng, boot, preds, mods):
    result = {}
    for group, idx in groups.items():
        summary = {}
        draws = rng.integers(0, len(idx), size=(boot, len(idx)))
        for key in captures[0]:
            a, b = [c[key][idx].to(device) for c in captures]
            perm = torch.as_tensor(rng.permutation(a.shape[-1]), device=device)
            metrics = group_summary(a, b, perm, draws)
            if key == "heads":
                for token, head in zip(("a", "b"), (a, b)):
                    metrics[token]["head_rms"] = (
                        head.float()
                        .view(*head.shape[:-1], nheads, -1)
                        .square()
                        .mean((0, 1, 3))
                        .sqrt()
                        .tolist()
                    )
            if preds and key == "hidden":
                for member, x, pr in zip(("a", "b"), (a, b), preds):
                    metrics[member].update(diagnostic(x, pr))
            if key == "ffn":
                metrics.update(compare_inputs(*mods, a, b))
            summary[key] = metrics
        result[group] = summary
    return result


@torch.inference_mode()
def run(family, device, root, config="configs/stats.json"):
    start = time.monotonic()
    cfg = json.loads(Path(config).read_text())
    names = cfg["pairs"][family]
    rng = np.random.default_rng(cfg["seed"])
    torch.set_num_threads(6)
    torch.manual_seed(cfg["seed"])
    torch.backends.cuda.matmul.allow_tf32 = False
    root = Path(root) / family
    root.mkdir(exist_ok=True, parents=True)
    ids, groups, meta = input_manifest(names, cfg)
    meta["config"] = cfg
    print("identical input", names, ids.shape, flush=True)
    models = [load_model(n) for n in names[:2]]
    meta["control"] = check_reload(models[0], ids, device, names[0])
    print("control", meta["control"], flush=True)
    assert max(meta["control"]["repeat_rel"], meta["control"]["reload_rel"]) < 1e-6
    assert meta["control"]["permutation_rel"] < cfg["relative_bf16_logit_tolerance"]
    save_json(root / "meta.json", meta)
    depth = len(models[0].model.layers)
    selected = {1, depth // 2, depth}
    captures = [collect(m, ids, device) for m in models]
    print("captured", depth, flush=True)
    base = models[0] if names[0] == names[2] else load_model(names[2])
    # The base coincides with A in the Qwen pair. Reuse that observation.
    embed = [m.model.embed_tokens.weight for m in [*models, base]]
    save_json(root / "embedding.json", pair_stats(*(x.to(device) for x in embed), cfg["svd"]))
    for i in range(depth):
        mods = [m.model.layers[i].to(device) for m in models]
        bl = base.model.layers[i].to(device)
        layer = {"index": i + 1, "weights": {}}
        for path, w in get_weight_pairs([*mods, bl]):
            layer["weights"][path] = pair_stats(*w, cfg["svd"])
        if i + 1 in selected:
            layer["control"] = repeat_control(mods[0].mlp, captures[0][i]["ffn"].to(device), cfg["seed"])
            assert (
                max(
                    layer["control"][k]
                    for k in ("permuted_relative", "expanded_relative", "restored_relative")
                )
                < cfg["relative_fp32_mlp_tolerance"]
            )
            preds = [
                prediction(l, family == "qwen", device, cfg["seed"] + i, cfg["quadrature"]) for l in mods
            ]
        else:
            preds = None
        layer["activation"] = changes_by_group(
            [t[i] for t in captures],
            groups,
            models[0].config.num_attention_heads,
            device,
            rng,
            cfg["bootstrap"],
            preds,
            mods,
        )
        save_json(root / f"layer-{i + 1:02}.json", layer)
        print("completed", family, i + 1, "elapsed", round(time.monotonic() - start, 2), flush=True)
        for m in [*mods, bl]:
            m.cpu()
        for t in captures:
            t[i] = None
    meta.update(wall_seconds=time.monotonic() - start, peak_bytes=torch.cuda.max_memory_allocated(device))
    save_json(root / "meta.json", meta)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("family", choices=("qwen", "olmo"))
    p.add_argument("--device", default="cuda:6")
    p.add_argument("--output", default="results/m0")
    a = p.parse_args()
    run(a.family, a.device, a.output)
