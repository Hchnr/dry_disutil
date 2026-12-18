"""Draw the primary, paired specialty comparison in Chinese from the scored CSV."""

import csv
import json
import math
from pathlib import Path

LABELS = {
    "olmo-base": "公共底座",
    "olmo-math": "数学教师",
    "olmo-code": "代码教师",
    "mean": "直接平均",
    "allocate": "按误差分配",
    "pair": "每对留一",
    "random": "随机配额",
    "math_ffn": "数学 FFN",
    "code_ffn": "代码 FFN",
    "task": "Task Arithmetic",
    "ties": "TIES",
    "tsv": "TSV",
    "actmat": "ACTMat",
}


def render(rows, same):
    navy, teal, blue, gray, grid = "#153246", "#00776a", "#275ac2", "#526879", "#d5e1e7"
    drawn = [name for name in LABELS if not (same and name in ("pair", "random"))]
    lo = min(-5, 5 * math.floor(min(float(rows[k]["specialty_low"]) for k in drawn) / 5))
    hi = max(5, 5 * math.ceil(max(float(rows[k]["specialty_high"]) for k in drawn) / 5))
    left, right = 620, 930
    h = 235 + len(drawn) * 41
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1240 {h}" width="1240" height="{h}" '
        'role="img" font-family="Noto Sans CJK SC, Microsoft YaHei, sans-serif">',
        "<title>OLMo 3 两位完整教师和原宽度候选的正式成绩</title>",
        f'<rect width="1240" height="{h}" fill="white"/>',
    ]

    def text(x, y, value, color=navy, size=15, weight=400, anchor="middle"):
        svg.append(
            f'<text x="{x}" y="{y}" fill="{color}" text-anchor="{anchor}" '
            f'font-size="{size}" font-weight="{weight}">{value}</text>'
        )

    def X(score):
        return left + (score - lo) / (hi - lo) * (right - left)

    text(36, 44, "OLMo 3 7B　｜　等参数融合与完整教师", size=24, weight=600, anchor="start")
    text(
        36,
        76,
        "正式测试　·　GSM8K 1,319 题，数学上限 512 个 token　·　HumanEval 164 题，贪心生成一次",
        color=gray,
        size=15,
        anchor="start",
    )
    text(36, 123, "模型", weight=600, anchor="start")
    for x, name in [
        (267, "数学 %"),
        (370, "代码 %"),
        (478, "综合 %"),
        (775, "综合分相对最佳教师的差值"),
        (990, "差值"),
        (1130, "通用均分变化"),
    ]:
        text(x, 123, name, weight=600)
    for i, name in enumerate(drawn):
        y = 162 + i * 41
        if name == "allocate" or i % 2 == 0:
            fill = "#e3f5f0" if name == "allocate" else "#f4f8fa"
            svg.append(f'<rect x="24" y="{y - 24}" width="1190" height="40" fill="{fill}"/>')
    ticks = range(lo, hi + 1, 5 if hi - lo <= 40 else 10)
    for tick in sorted({*ticks, 0, hi}):
        x = X(tick)
        stroke = navy if tick == 0 else grid
        svg.append(f'<path d="M{x} 135 V{h - 95}" stroke="{stroke}" stroke-dasharray="4 3"/>')
        text(x, h - 71, f"{tick:+d}" if tick else "0", color=gray, size=13)
    for i, name in enumerate(drawn):
        y = 162 + i * 41
        row = rows[name]
        color = teal if name == "allocate" else blue if name in ("olmo-math", "olmo-code") else navy
        text(36, y, LABELS[name], color, 15, 600, "start")
        for x, key in [(267, "gsm8k"), (370, "humaneval"), (478, "specialty")]:
            text(x, y, f"{float(row[key]):.2f}", color, 15, 600 if x == 478 else 400)
        delta, low, high = [float(row[k]) for k in ("specialty_vs_best", "specialty_low", "specialty_high")]
        svg.append(f'<path d="M{X(low)} {y - 5} H{X(high)}" stroke="{color}" stroke-width="2.5"/>')
        svg.append(f'<circle cx="{X(delta)}" cy="{y - 5}" r="4.6" fill="{color}"/>')
        text(990, y, f"{delta:+.2f}", color)
        text(1130, y, f"{float(row['macro_pp']):+.2f}", color)
    text(
        36,
        h - 43,
        "差值单位均为百分点。横线表示配对 95% 区间，每次重采样重选综合分更高的教师。通用均分以公共底座为参照。",
        color=gray,
        size=14,
        anchor="start",
    )
    if same:
        text(
            36,
            h - 18,
            "每对留一和同交换数随机与按误差分配的权重完全相同，图中合并展示。数学截断的影响另见长度对照表。",
            color=gray,
            size=14,
            anchor="start",
        )
    return "\n".join(svg + ["</svg>"]) + "\n"


if __name__ == "__main__":
    root = Path("reports")
    identity = json.loads((root / "f/identity.json").read_text())
    same = all(
        identity[k]["identical_weights"] and identity[k]["identical_config"] for k in ("pair", "random")
    )
    with (root / "f_formal.csv").open() as f:
        rows = {row["name"]: row for row in csv.DictReader(f)}
    (root / "f_quality.svg").write_text(render(rows, same))
