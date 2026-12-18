"""Render the S quality curves and the two-factor paired calibration analysis."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter

NAVY, MUTED, GRID = "#163448", "#476071", "#dce5e9"
BLUE, TEAL, GRAY, GOLD = "#2553bd", "#007c70", "#697889", "#be590e"
plt.rcParams.update({"svg.hashsalt": "drydistill", "axes.labelcolor": MUTED,
                     "text.color": NAVY, "axes.edgecolor": GRID,
                     "xtick.color": MUTED, "ytick.color": MUTED, "font.size": 10})


def style(ax):
    ax.grid(axis="y", color=GRID, linewidth=.8)
    ax.set_axisbelow(True)
    for pos in ("right", "top", "left"):
        ax.spines[pos].set_visible(False)
    ax.tick_params(axis="both", which="both", length=0, pad=8)


def save(fig, output, preview):
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, metadata={"Date": None})
    if preview is not None:
        fig.savefig(preview / (output.stem + ".png"), dpi=130)
    plt.close(fig)


def quality(rows, folder, preview):
    teacher = rows["qwen"]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.25))
    fig.subplots_adjust(left=.078, right=.977, wspace=.23, top=.696, bottom=.215)
    fig.text(.05, .908, "Qwen2.5-0.5B   /   Compression and quality", size=17, weight="bold")
    fig.text(.05, .847, f"Teacher: {teacher['macro']:.2f}% macro accuracy, {teacher['ppl']:.2f} perplexity.   "
                        "Calibration: 32 × 512 tokens, no fine-tuning.", color=MUTED, size=10.5)
    for i, (key, label, threshold) in enumerate([
        ("macro_pp", "Accuracy change (percentage points)", -1),
        ("ppl_ratio", "WikiText-2 perplexity ratio (log scale)", 1.05),
    ]):
        ax = axes[i]
        style(ax)
        ax.set_title(label, loc="left", fontweight="bold", size=11, pad=10)
        if i == 1:
            ax.set_yscale("log")
            ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:,.0f}×"))
        for method, color, mark, name in (
            ("norm", GRAY, "^", "Magnitude pruning"),
            ("weight_weight", BLUE, "o", "Weight-only"),
            ("cal_cal32", TEAL, "s", "Calibrated pairs + coefficients"),
        ):
            records = [teacher] + [rows[f"{m}_{method}"] for m in [4480, 4096, 3328]]
            x = np.array([r["reduction_percent"] for r in records])
            y = np.array([r[key] for r in records])
            low = np.array([r[key + "_low"] for r in records])
            high = np.array([r[key + "_high"] for r in records])
            ax.errorbar(x, y, yerr=[y - low, high - y], color=color, lw=2, capsize=3,
                        elinewidth=1.5, label=name, marker=mark, ms=5.5)
        rand = rows["4096_random"]
        ax.errorbar(rand["reduction_percent"], rand[key],
                    yerr=[[rand[key] - rand[key + "_low"]], [rand[key + "_high"] - rand[key]]],
                    color=GOLD, label="Random (one seed)", marker="D", capsize=3, ms=5.5)
        ax.axhline(threshold, linestyle=(0, (3, 3)), color="#ab4353", lw=1.2, label="Quality limit")
        ax.set_xlim(-.6, 20.68)
        ax.set_xticks(x, ["0%"] + [f"{q:.2f}%" for q in x[1:]])
        ax.set_xlabel("Reduction in total parameters", labelpad=10)
        if i == 0:
            ax.set_ylim(bottom=min(-30, ax.get_ylim()[0]), top=2.5)
        else:
            ax.set_ylim(bottom=.73, top=ax.get_ylim()[1]*1.12)
            ax.minorticks_off()
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="center", bbox_to_anchor=(.5, .784),
               frameon=False, ncol=5, fontsize=9.4, handlelength=1.8, columnspacing=1.8)
    fig.text(.05, .043, "95% paired bootstrap intervals over questions or articles. "
                         "Accuracy is the unweighted mean of PIQA, ARC-Easy and HellaSwag.",
             size=9, color=MUTED)
    save(fig, folder / "s_quality.svg", preview)


def factorial(data, folder, preview):
    fig, ax = plt.subplots(figsize=(10, 4.3))
    fig.subplots_adjust(left=.212, right=.71, top=.69, bottom=.249)
    fig.text(.04, .887, "Where does calibration help?", size=17, weight="bold")
    fig.text(.04, .81, "FFN width 4,096   /   Change in macro accuracy, in percentage points", color=MUTED)
    ax.axvline(0, color=GRAY, lw=1)
    ax.grid(axis="x", color=GRID, lw=.8)
    ax.set_axisbelow(True)
    ax.tick_params(axis="both", length=0, pad=7)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.set_xlim(-3, 13)
    ax.set_ylim(-.5, 5.5)
    ax.set_yticks([4.5, 2.5, .5], ["Pair selection", "Coefficient", "Interaction"])
    for i, effect in enumerate(["selection", "coefficient", "interaction"]):
        for n, color, marker, offset in [(4, BLUE, "o", .32), (32, TEAL, "s", -.32)]:
            row = data[f"4096_{effect}_{n}"]
            mid, lo, hi = [row[k] for k in ("macro_pp", "macro_pp_low", "macro_pp_high")]
            y = 4.5 - 2*i + offset
            ax.errorbar(mid, y, xerr=[[mid - lo], [hi - mid]], color=color, marker=marker,
                        ms=6, capsize=4, lw=2, label=f"{n} × 512 tokens" if i == 0 else None)
            ax.text(13.8, y, f"{mid:+.3f}  [{lo:+.3f}, {hi:+.3f}]", va="center", size=9.5,
                    color=color, fontfamily="DejaVu Sans Mono")
    ax.legend(frameon=False, ncol=2, loc="upper left", bbox_to_anchor=(-.01, 1.24), fontsize=9)
    fig.text(.75, .719, "Estimate [95% interval]", color=MUTED, size=9.5)
    fig.text(.04, .079, "Main effects average the two paired differences at fixed levels of the other factor. "
                        "Interaction is the difference of those differences.", color=MUTED, size=8.7)
    save(fig, folder / "s_calibration.svg", preview)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results/eval"))
    parser.add_argument("--output", type=Path, default=Path("reports"))
    parser.add_argument("--preview", type=Path)
    args = parser.parse_args()
    quality({r["name"]: r for r in json.loads((args.root / "s_vs_qwen.json").read_text())},
            args.output, args.preview)
    factorial({r["name"]: r for r in json.loads((args.root / "s_contrasts.json").read_text())},
              args.output, args.preview)
