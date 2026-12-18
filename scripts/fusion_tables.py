"""Render the fixed-width comparison and per-layer tables from fusion_report.

Reads only the JSON outputs in results/f. Run after the preliminary or final
audit. Figures and tables contain local replay diagnostics, not task scores.
"""

import argparse
import csv
import json
from html import escape
from pathlib import Path

VARIANTS = {
    "mean": "直接平均",
    "math_ffn": "仅用数学 FFN",
    "code_ffn": "仅用代码 FFN",
    "double": "临时双宽",
    "pair": "每对留一",
    "random": "同次数随机分配",
    "allocate": "按误差分配",
}
METRICS = ("pre_double", "post_double", "post_teacher_mean", "post_math", "post_code")


def write_csv(path, rows):
    keys = dict.fromkeys(key for row in rows for key in row)
    with path.open("w", newline="", encoding="utf-8") as dest:
        writer = csv.DictWriter(dest, fieldnames=list(keys))
        writer.writeheader()
        writer.writerows(rows)


def diagnostic_plot(data, records):
    """Aligned bars use the same scale and explicit values for all three targets."""
    names = [k for k in VARIANTS if k in data]
    limit = max(max(data[k][metric] for metric in METRICS[:3]) for k in names) or 1.0
    count = records["allocate"]["allocation"]
    n = len(names)
    height = 260 + 51 * n
    pieces = [
        f'<svg xmlns="http://www.w3.org/2000/svg" role="img" width="1120" height="{height}" '
        f'viewBox="0 0 1120 {height}" font-family="Noto Sans CJK SC,Microsoft YaHei,sans-serif">',
        "<title>OLMo 3 同输入重放的前馈层相对误差</title>",
        f'<rect width="1120" height="{height}" fill="#fff"/>',
    ]

    def text(x, y, value, *, size=15, weight=400, anchor="start", color="#183448"):
        pieces.append(
            f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" '
            f'text-anchor="{anchor}" fill="{color}">{escape(value)}</text>'
        )

    text(30, 42, "OLMo 3    /    两位教师的前馈层能否共用一组通道？", size=24, weight=650)
    text(
        30,
        77,
        f'按误差分配在 {count["groups"]:,} 对通道中交换 {count["doubled"]:,} 次，'
        f'涉及 {count["layers_with_doubles"]} 层。各列展示相对 L2 误差，越小越好。',
        size=16,
        color="#466175",
    )
    text(30, 128, "构造方法", weight=600)
    for j, heading in enumerate(("归一化前", "先平均再归一化", "先归一化再平均")):
        text(211 + 298 * j, 128, heading, weight=600)
    pieces.append('<path d="M30 144 H1086" stroke="#bfccd3"/>')
    for i, name in enumerate(names):
        y = 176 + 51 * i
        highlight = name == "allocate"
        if highlight:
            pieces.append(f'<rect x="20" y="{y-28}" width="1078" height="48" rx="4" fill="#e9f4f2"/>')
        text(30, y, VARIANTS[name], weight=600 if highlight else 400)
        for j, metric in enumerate(METRICS[:3]):
            value = data[name][metric]
            x = 211 + 298 * j
            length = 164 * value / limit
            fill = "#087c70" if highlight else "#62809a"
            pieces.extend(
                [
                    f'<rect x="{x}" y="{y-14}" width="164" height="14" rx="2" fill="#eef2f4"/>',
                    f'<rect x="{x}" y="{y-14}" width="{length:.4f}" height="14" rx="2" fill="{fill}"/>',
                ]
            )
            label = f"{value:.3%}" if value == 0 or value >= 1e-5 else "< 0.001%"
            text(x + 246, y, label, anchor="end", weight=600 if highlight else 400)
    foot = 164 + 51 * n
    pieces.append(f'<path d="M30 {foot} H1086" stroke="#bfccd3"/>')
    text(
        30,
        foot + 31,
        "第一列以两位教师的原始输出均值为参照。后两列均比较归一化后的输出，列名表示参照值的计算顺序。",
        color="#466175",
    )
    text(
        30,
        foot + 60,
        "逐层重放两位教师各自产生的输入，汇总所有层、文档和两种输入的平方误差。三列使用同一刻度。",
        color="#466175",
    )
    pieces.append("</svg>")
    return "\n".join(pieces)


def render(root, output):
    report = json.loads((root / "summary.json").read_text())
    models, diagnostics = report["models"], report["relative_l2"]
    if "allocate" not in diagnostics.get("all", {}):
        raise ValueError("requires an audited allocate export and the local replay diagnostics")
    output.mkdir(parents=True, exist_ok=True)
    summary, layers = [], []
    for name, model in models.items():
        row = {"method": name, **{k: v for k, v in model.items() if k not in {"allocation", "batch_methods"}}}
        row.update(
            {
                ("assigned_slots_total" if k == "width" else k): v
                for k, v in model.get("allocation", {}).items()
            }
        )
        row["batch_methods"] = "+".join(model["batch_methods"])
        if name in diagnostics["all"]:
            stats = diagnostics["all"][name]
            for k in METRICS:
                row[k] = stats[k]
                key = "allocate_minus_method_" + k
                row[key] = stats[key]["estimate"]
                row[key + "_low"], row[key + "_high"] = stats[key]["ci95"]
            raw = json.loads((root / f"{name}.json").read_text())
            mapping = {r["layer"]: r for r in raw["layers"]}
            probe = json.loads((root / f"{name}_probe.json").read_text())
            for i, vals in enumerate(probe["per_layer"]):
                detail = {k: v for k, v in mapping.get(i, {}).items() if k not in {"layer", "mapping"}}
                layers.append({"method": name, "layer_1_based": i + 1, **detail, **vals})
        summary.append(row)
    write_csv(output / "local.csv", summary)
    write_csv(output / "layers.csv", layers)
    (output / "local.svg").write_text(diagnostic_plot(diagnostics["all"], models))
    if (root / "delta_norms.json").exists():
        updates = json.loads((root / "delta_norms.json").read_text())
        write_csv(output / "updates.csv", [{"parameter_group": k, **v} for k, v in updates.items()])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results/f"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    render(args.root, args.output or args.root)
