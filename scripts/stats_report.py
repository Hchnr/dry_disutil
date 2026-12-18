"""Summarize all layers of a completed M0 pair. Only consume precomputed measurements."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def matrix_row(layer, key, stat):
    row = dict(
        layer=layer,
        projection=key,
        cosine=stat["cosine"],
        relative=stat["relative_change"],
        delta_cosine=stat.get("delta_cosine"),
    )
    for side in ("a", "b", "delta_a", "delta_b"):
        item = stat[side]
        row[side + "_std"] = item["std"]
        row[side + "_mean"] = item["mean"]
        row[side + "_top16"] = item.get("top16_energy_estimate")
        for axis in ("row", "col"):
            for q, v in zip((50, 95, 99), item[axis + "_norm"]):
                row[f"{side}_{axis}_p{q}"] = v
    return row


def activation_row(index, group, obs):
    domain, split = group.split("_")
    h = obs["hidden"]
    row = dict(
        layer=index,
        domain=domain,
        split=split,
        matched=h["channel_corr"],
        shuffled=h["shuffled_corr"],
        top_overlap=h["top_overlap"],
        independent=obs["ffn_out"]["relative"],
        shared_a=obs["ffn"]["shared_a_raw"],
        shared_b=obs["ffn"]["shared_b_raw"],
        natural_rms_sd=h["natural_rms_variation_a"],
    )
    row["rms_b_minus_a"], row["ci_low"], row["ci_high"] = h["rms_delta_b_a_ci"]
    for side in ("a", "b"):
        for key in (
            "mean",
            "rms",
            "positive",
            "top1_energy",
            "p95_over_median_energy",
            "energy_rho",
            "norm_rho",
            "energy_overlap",
            "energy_relative",
            "second_moment_rho",
            "cross_relative",
            "nearest_overlap",
        ):
            row[side + "_" + key] = h[side].get(key)
    return row


def module_tables(index, group, obs):
    """Expand precomputed module measurements. Heads are numbered from one."""
    domain, split = group.split("_")
    info = dict(layer=index, domain=domain, split=split)
    modules, heads = [], []
    for site, item in obs.items():
        diff, low, high = item["rms_delta_b_a_ci"]
        row = dict(
            **info,
            site=site,
            relative=item["relative"],
            matched=item["channel_corr"],
            shuffled=item["shuffled_corr"],
            top_overlap=item["top_overlap"],
            rms_b_minus_a=diff,
            ci_low=low,
            ci_high=high,
            shared_a_post=item.get("shared_a_post"),
            shared_b_post=item.get("shared_b_post"),
        )
        for side in ("a", "b"):
            x = item[side]
            for key in ("mean", "rms", "positive", "top1_energy", "mean_abs_bias", "p95_over_median_energy"):
                row[f"{side}_{key}"] = x[key]
            for q, v in zip((50, 95, 99), x["abs_quantiles"], strict=True):
                row[f"{side}_abs_p{q}"] = v
            row[f"{side}_doc_rms_sd"] = float(np.std(item["doc_rms_" + side], ddof=1))
        modules.append(row)
        if site == "heads":
            rms = zip(item["a"]["head_rms"], item["b"]["head_rms"], strict=True)
            for i, (a, b) in enumerate(rms, start=1):
                heads.append(dict(**info, head=i, a_rms=a, b_rms=b, rms_b_minus_a=b - a))
    return modules, heads


def controls(family, meta, layers):
    """Keep reconstruction and automatic matching separate from model drift."""
    by_layer = {layer["index"]: layer["control"] for layer in layers if "control" in layer}
    if set(by_layer) != {1, len(layers) // 2, len(layers)}:
        raise ValueError("Missing or unexpected control layer")
    fp32 = meta["config"]["relative_fp32_mlp_tolerance"]
    bf16 = meta["config"]["relative_bf16_logit_tolerance"]
    fields = ("expanded_relative", "permuted_relative", "restored_relative")
    model = meta["control"]
    sites = {
        "residual": "本层入口的残差流",
        "heads": "各注意力头拼接后、进入输出投影之前",
        "norm": (
            "注意力输出加回残差后，进入 post_attention_layernorm 之前"
            if family == "qwen"
            else "注意力分支输出投影后、加回残差前，进入 post_attention_layernorm 之前"
        ),
        "norm_out": "post_attention_layernorm 的输出",
        "ffn": "前馈层输入",
        "hidden": "门控乘积，进入下投影之前",
        "ffn_out": "下投影输出",
    }
    if family == "olmo":
        sites["post_ffn"] = "前馈分支归一化后、加回残差之前"
    return {
        "models": dict(zip(("a", "b"), meta["models"][:2], strict=True)),
        "sites": sites,
        "columns": {
            "layer_head": "层和注意力头从 1 编号。heads.csv 分头报告 RMS，modules.csv 的 heads 合并全部头。",
            "relative": "模型间相对 L2 差，分母为甲在当前观测位置的 L2 范数。",
            "matched_shuffled": "同编号及单次随机打乱后，各通道在相同位置的相关系数中位数。",
            "top_overlap": "按平方和排序，两个模型的前 1% 通道集合重合率。",
            "top1_energy": "该模型前 1% 通道的能量份额。",
            "abs_p50_p95_p99": "该观测位置全部激活绝对值的分位数。",
            "doc_rms_sd": "组内各文档 RMS 的样本标准差。",
            "rms_b_minus_a": "modules.csv 为逐文档 RMS 差的均值，ci_low 和 ci_high 是按文档配对重采样的 95% 区间。heads.csv 为整组汇总后的 RMS 差。",
            "shared_a_post_shared_b_post": "仅 OLMo 的 ffn 行填写。两模型共用甲或乙的输入，比较前馈分支各自归一化后的输出。",
        },
        "bootstrap": meta["config"]["bootstrap"],
        "bf16_logits": {
            **model,
            "positions": 24,
            "permutation_layer": 1,
            "relative_tolerance": bf16,
            "repeat_reload_pass": max(model["repeat_rel"], model["reload_rel"]) < 1e-6,
            "permutation_pass": model["permutation_rel"] < bf16,
        },
        "fp32_mlp": {
            "checkpoint": model["checkpoint"],
            "positions_per_layer": 16,
            "relative_tolerance": fp32,
            "known_mapping_pass": all(max(row[k] for k in fields) < fp32 for row in by_layer.values()),
            "auto_match_pass": all(
                row["auto_match_rate"] == 1 and row["matched_activation_relative"] < fp32
                for row in by_layer.values()
            ),
            "layers": by_layer,
        },
    }


def table(fname, rows):
    with fname.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def chart(filename, family, depth, weights, acts):
    title = {"qwen": "Qwen2.5-0.5B　基座版与指令版", "olmo": "OLMo 3 7B　数学与代码教师"}[family]
    navy, muted, grid, teal, blue, gold = "#102e42", "#486476", "#dae4e8", "#00796d", "#2657bd", "#bd560f"
    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="726" viewBox="0 0 1100 726" '
        'role="img" font-family="Noto Sans CJK SC, Microsoft YaHei, sans-serif">',
        f"<title>{title}逐层统计对照</title>",
        '<rect width="1100" height="726" fill="white"/>',
    ]

    def text(x, y, s, size=13, fill=muted, weight=400, anchor="start"):
        out.append(
            f'<text x="{x}" y="{y}" font-size="{size}" fill="{fill}" font-weight="{weight}" '
            f'text-anchor="{anchor}">{s}</text>'
        )

    def line(x, y, u, v, color, width=1):
        out.append(f'<path d="M{x:.1f} {y:.1f}L{u:.1f} {v:.1f}" stroke="{color}" stroke-width="{width}"/>')

    def panel(x, y, label, series, minimum, maximum, decimals, unit=""):
        text(x - 44, y - 57, label, 17, navy, 600)
        for i, (name, _, color) in enumerate(series):
            left = x - 43 + 150 * i
            line(left, y - 30, left + 19, y - 30, color, 3)
            text(left + 25, y - 25, name)
        w, h = 430, 158
        X = lambda index: x + (index - 1) / (depth - 1) * w
        Y = lambda v: y + h * (maximum - v) / (maximum - minimum)
        for v in np.linspace(minimum, maximum, 5):
            line(x, Y(v), x + w, Y(v), grid)
            text(x - 9, round(Y(v)) + 4, f"{v:.{decimals}f}{unit}", 12, anchor="end")
        for i in [1, depth // 4, depth // 2, 3 * depth // 4, depth]:
            text(round(X(i)), y + h + 21, str(i), 12, anchor="middle")
        text(x + w + 18, y + h + 21, "层", 12)
        for _, values, color in series:
            points = " ".join(f"{X(i):.1f},{Y(v):.1f}" for i, v in enumerate(values, 1))
            out.append(f'<polyline points="{points}" stroke="{color}" stroke-width="2.6" fill="none"/>')

    def matrix(key):
        return [r["cosine"] for r in weights if r["projection"] == key]

    def series(key, factor=1):
        return [
            factor * np.median([r[key] for r in acts if r["layer"] == i and r["split"] == "replication"])
            for i in range(1, depth + 1)
        ]

    text(36, 49, title, 25, navy, 600)
    text(
        36,
        79,
        "相同输入下比较每层。激活曲线取通用、数学、代码三个复核组的中位数，每组 8 篇，每篇 128 个位置。",
        15,
    )
    curves = [
        ("门控投影", matrix("mlp.gate_proj"), teal),
        ("上投影", matrix("mlp.up_proj"), blue),
        ("下投影", matrix("mlp.down_proj"), gold),
    ]
    lo = min(min(v) for _, v, _ in curves)
    step = 10 ** np.floor(np.log10(max(1e-6, 1 - lo)))
    low = 1 - np.ceil((1 - lo) / step) * step
    panel(91, 165, "权重矩阵展平后的余弦相似度", curves, low, 1, int(1 - np.log10(step)))
    panel(
        620,
        165,
        "门控乘积在相同位置上的通道相关中位数",
        [("同编号", series("matched"), teal), ("随机打乱", series("shuffled"), gold)],
        -0.1,
        1.1,
        2,
    )
    panel(
        91,
        451,
        "通道能量的集中程度和高能通道重合率",
        [
            ("前 1% 重合率", series("top_overlap", 100), blue),
            ("甲的能量占比", series("a_top1_energy", 100), teal),
            ("乙的能量占比", series("b_top1_energy", 100), gold),
        ],
        0,
        100,
        0,
        "%",
    )
    differences = [
        ("各自前向", series("independent", 100), gold),
        ("共用甲输入", series("shared_a", 100), teal),
        ("共用乙输入", series("shared_b", 100), blue),
    ]
    peak = max(max(v) for _, v, _ in differences)
    ceiling = max(4, np.ceil(peak / 4) * 4)
    panel(620, 451, "下投影输出相对差异，归一化之前", differences, 0, ceiling, 0, "%")
    text(
        36,
        680,
        "甲、乙按标题顺序排列。能量占比指该模型能量最高的 1% 通道所占份额。右下图以甲的输出范数为分母。",
        14,
    )
    text(36, 705, "左上图纵轴放大了接近 1 的区间。逐层原值、分域复核与文档重采样区间见同名表格。", 14)
    filename.write_text("\n".join(out + ["</svg>"]) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("family", choices=["qwen", "olmo"])
    args = parser.parse_args()
    root = Path("results/m0") / args.family
    meta = json.loads((root / "meta.json").read_text())
    if "wall_seconds" not in meta:
        raise ValueError("Run incomplete")
    output = Path("reports") / args.family
    output.mkdir(exist_ok=True, parents=True)
    weights = [matrix_row(0, "embed_tokens", json.loads((root / "embedding.json").read_text()))]
    acts, modules, heads = [], [], []
    layers = [json.loads(p.read_text()) for p in sorted(root.glob("layer-*.json"))]
    if [r["index"] for r in layers] != list(range(1, {"qwen": 25, "olmo": 33}[args.family])):
        raise ValueError("Missing layer")
    checks = controls(args.family, meta, layers)
    for layer in layers:
        i = layer["index"]
        weights.extend(matrix_row(i, k, v) for k, v in layer["weights"].items())
        if layer["activation"].keys() != meta["groups"].keys():
            raise ValueError(f"Unexpected groups at layer {i}")
        for group, obs in layer["activation"].items():
            if obs.keys() != checks["sites"].keys():
                raise ValueError(f"Unexpected observation sites at layer {i}/{group}")
            acts.append(activation_row(i, group, obs))
            measurements, per_head = module_tables(i, group, obs)
            modules.extend(measurements)
            heads.extend(per_head)
    table(output / "weights.csv", weights)
    table(output / "activation.csv", acts)
    table(output / "modules.csv", modules)
    table(output / "heads.csv", heads)
    (output / "controls.json").write_text(
        json.dumps(checks, indent=2, allow_nan=False, ensure_ascii=False) + "\n"
    )
    chart(output / "statistics.svg", args.family, len(layers), weights, acts)


if __name__ == "__main__":
    main()
