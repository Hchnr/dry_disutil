"""Regenerate Chinese S-line tables and SVG from frozen diagnostic data only."""

import argparse
import json
from html import escape
from pathlib import Path

import numpy as np

LABELS = {
    "weight": "权重积分",
    "cosine": "余弦选择",
    "fixed_pair_cal32": "原配对校准",
    "selected_cal32": "校准选择与补偿",
}
TABLE_LABELS = {
    "random": "随机选择",
    "cosine": "余弦选择",
    "even": "仅偶部选择",
    "weight": "权重积分",
    "fixed_pair_cal4": "原配对校准 4 段",
    "fixed_pair_cal32": "原配对校准 32 段",
    "selected_cal4": "校准选择与补偿 4 段",
    "selected_cal32": "校准选择与补偿 32 段",
    "diag_best_c_only": "事后最优系数",
    "diag_best_pair_and_c": "事后最优配对与系数",
}
COLORS = ("#b44e37", "#d8e0e8", "#58a4a1", "#11564f")


def svg_text(x, y, s, *, size=16, bold=False, anchor="start", color="#132b3d"):
    return (
        f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}" '
        f'font-weight="{600 if bold else 400}" fill="{color}">{escape(s)}</text>'
    )


def gain_plot(model, panels):
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1080 818" width="1080" '
        'height="818" role="img" font-family="Noto Sans CJK SC, Microsoft YaHei, sans-serif">',
        f"<title>{escape(model)} 替代收益分布</title>",
        '<rect width="1080" height="818" fill="#ffffff"/>',
        svg_text(34, 48, f"{model}    |    单通道替代能挽回多少误差？", size=25, bold=True),
        svg_text(
            34,
            82,
            "条形长度表示各收益区间的通道数量占比。收益以直接删除对应通道为参照，负值表示补偿有害。",
            color="#526779",
        ),
    ]
    for j, (color, label) in enumerate(
        zip(COLORS, ["负收益", "0 至不足 1%", "1% 至不足 10%", "10% 及以上"])
    ):
        x = 34 + j * 202
        parts.extend(
            [
                f'<rect x="{x}" y="105" width="18" height="16" rx="3" fill="{color}"/>',
                svg_text(x + 26, 119, label, size=15),
            ]
        )
    parts.extend(
        [
            svg_text(902, 122, "中位数", anchor="end", size=15, bold=True),
            svg_text(1040, 122, "能量加权均值", anchor="end", size=15, bold=True),
        ]
    )
    for j, (layer, data) in enumerate(panels.items()):
        y = 164 + j * 201
        parts.append(svg_text(34, y, f"第 {layer} 层", size=18, bold=True))
        parts.append(
            svg_text(
                158,
                y,
                f"能量最大的 3 个通道合计占 {data['share_top3']:.1%} 的原始输出能量",
                size=15,
                color="#526779",
            )
        )
        for k, (key, title) in enumerate(LABELS.items()):
            row = data["rows"][key]
            y0 = y + 31 + 37 * k
            parts.append(svg_text(34, y0 + 4, title, size=15))
            x = 192.0
            for i, rate in enumerate(row["hist"]):
                w = 604 * rate
                parts.append(
                    f'<rect x="{x:.2f}" y="{y0-15}" width="{w:.2f}" height="25" fill="{COLORS[i]}"/>'
                )
                if rate > 0.09:
                    parts.append(
                        svg_text(
                            round(x + w / 2),
                            y0 + 3,
                            f"{rate:.0%}",
                            size=14,
                            anchor="middle",
                            color="#102f45" if i in (1, 2) else "white",
                        )
                    )
                x += w
            parts.extend(
                [
                    svg_text(902, y0 + 3, f"{row['median']:.2%}", anchor="end"),
                    svg_text(1040, y0 + 3, f"{row['weighted']:.2%}", anchor="end", bold=True),
                ]
            )
        parts.append(f'<path d="M34 {y+168} H1040" stroke="#ced8df"/>')
    parts.append(
        svg_text(
            34,
            780,
            "先冻结权重预测，再在留出的 WikiText-2 片段上比较。校准版使用训练集 32 × 512 个 token。",
            size=15,
            color="#526779",
        )
    )
    parts.append("</svg>")
    return "\n".join(parts)


def summarize(root: Path):
    report = json.loads((root / "m1.json").read_text())
    model = report["model"]
    panels = {}
    text = [
        f"# {model} 单通道替代诊断",
        "",
        "![单通道收益分布](gain.svg)",
        "",
        "各方法共用同一批待删通道与候选。前四种方法都用完整积分估算补偿系数。原配对校准保留权重积分选择的替代者。",
        "事后最优值来自验证片段，只衡量剩余空间。能量取被删通道在验证片段上的原始输出平方和。",
        "",
        "| 层 | 方法 | 能量加权收益 | 中位收益 | 负收益占比 | 去除能量最高三项后的加权收益 |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for layer, meta in report["layers"].items():
        raw = np.load(root / f"gain-{layer}.npz")
        energy = raw["source_energy"]
        keep = energy.argsort()[::-1][3:]
        p = panels[layer] = {
            "share_top3": 1 - energy[keep].sum() / energy.sum(),
            "zero_energy": int((energy == 0).sum()),
            "rows": {},
        }
        for key, title in TABLE_LABELS.items():
            values = raw[key]
            good = np.isfinite(values)
            hist = np.histogram(values[good], bins=[-np.inf, 0, 0.01, 0.1, np.inf])[0] / good.sum()
            entry = meta["gain"][key]
            row = p["rows"][key] = {**entry, "hist": hist.tolist()}
            np.testing.assert_allclose(np.average(values[good], weights=energy[good]), row["weighted"])
            trimmed = keep[good[keep]]
            row["weighted_without_top3"] = np.average(values[trimmed], weights=energy[trimmed])
            text.append(
                f"| {layer} | {title} | {row['weighted']:.3%} | {row['median']:.3%} | "
                f"{row['negative_fraction']:.2%} | {row['weighted_without_top3']:.3%} |"
            )
    text.extend(
        [
            "",
            "## 对候选的排序与截断检查",
            "",
            "秩相关先按每个待删通道计算，再对具有可区分排序的通道取平均。零能量通道不计入替代收益。",
            "截断检查只对每层最先抽中的 8 个通道穷举全部伙伴，比较的是高斯假设下的预测误差，未用验证文本选配对。",
            "",
            "| 层 | 零能量数 | 积分秩相关 | 仅偶部秩相关 | 余弦秩相关 | 截断漏选 | 误差增量占直接删除的比例 |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for layer, meta in report["layers"].items():
        rho = meta["spearman"]
        audit = meta["audit"]
        text.append(
            f"| {layer} | {panels[layer]['zero_energy']} | {rho['weight']:.4f} | "
            f"{rho['even']:.4f} | {rho['cosine']:.4f} | {audit['missed']}/{audit['rows']} | "
            f"{audit['mean_error_gap_vs_deletion']:.4%} |"
        )
    text.extend(
        [
            "",
            "去除前三项只用于观察结果对极端通道的敏感度，不改变原定的判定标准。该表评估单个通道的作用，不代表整网质量。",
            "",
            f"原始数据见 [m1.json](m1.json)，完整积分加权收益为正的层数为 {report['weight_positive_layers']}，"
            f"同时优于余弦选择的层数为 {report['weight_win_layers']}。",
            "",
        ]
    )
    (root / "summary.md").write_text("\n".join(text))
    (root / "gain.svg").write_text(gain_plot(model, panels))
    (root / "gain-summary.json").write_text(json.dumps(panels, indent=2, allow_nan=False) + "\n")


def depth_report(path: Path):
    info = json.loads(path.read_text())
    values = info["depth"]
    nll = np.array(values["teacher"]["doc_nll"])
    rng = np.random.default_rng(20261217)
    indices = rng.integers(len(nll), size=(10000, len(nll)))
    rows = [
        "# 从单层替换到全模型压缩",
        "",
        "在固定的 WikiText-2 验证片段上比较主档纯权重映射。每篇文档取一段，按文档配对重采样 10,000 次。",
        "这些值属于深度诊断，正式测试集结果另报。",
        "",
        "| 替换范围 | 困惑度 | 相对教师变化 | 变化的 95% 置信区间 |",
        "| --- | ---: | ---: | ---: |",
    ]
    labels = {
        "teacher": "教师",
        "layers_12_12": "第 12 层",
        "layers_11_14": "第 11–14 层",
        "all": "全部 24 层",
    }
    for name, metrics in values.items():
        delta = np.array(metrics["doc_nll"]) - nll
        lo, hi = np.quantile(np.expm1(delta[indices].mean(1)), [0.025, 0.975])
        rows.append(
            f"| {labels.get(name,name)} | {metrics['ppl']:.3f} | {np.expm1(delta.mean()):+.2%} | {lo:+.2%} 至 {hi:+.2%} |"
        )
    rows.extend(
        [
            "",
            "## 全层压缩的相对均方误差",
            "",
            "局部误差用学生的当前输入分别运行教师与学生 FFN。输入和输出漂移分别比较两条完整路径。各列都按对应参照张量的总能量归一化。",
            "",
            "| 层 | FFN 局部误差 | 输入漂移 | 输出漂移 |",
            "| --- | ---: | ---: | ---: |",
        ]
    )
    for layer, d in values["all"]["layers"].items():
        rows.append(
            f"| {layer} | {d['local_rel_mse']:.4f} | {d['input_rel_mse']:.4f} | {d['output_rel_mse']:.4f} |"
        )
    (path.parent / "depth.md").write_text("\n".join(rows) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results/s"))
    root = parser.parse_args().results
    for f in sorted(root.glob("*/m1.json")):
        summarize(f.parent)
    for name in ("export-diagnose.json", "export-all.json"):
        if (root / name).exists():
            depth_report(root / name)
            break
