"""Visualize the paired OPUS-100 byte-loss results on full and detail scales."""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt

REPORT = Path("reports/query_compact/olmo3_bpe_visibility")
LANGUAGES = {"en": "English", "zh": "Chinese", "ja": "Japanese", "hi": "Hindi", "ar": "Arabic", "ru": "Russian"}


def read(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return {(row["name"], row["cohort"]): tuple(float(row[k]) for k in ("change_percent", "lower", "upper"))
                for row in csv.DictReader(stream) if row["reference"] == "teacher"}


def series(axis, rows, key, labels, y_offset, color, mark, legend):
    values = [rows[key, code] for code in labels]
    points, lows, highs = zip(*values, strict=True)
    spread = [[x - l for x, l in zip(points, lows, strict=True)], [h - x for h, x in zip(highs, points, strict=True)]]
    axis.errorbar(points, [i + y_offset for i in range(len(labels))], xerr=spread, fmt=mark, color=color,
                  linewidth=1.2, markersize=5, capsize=2.5, label=legend)


def plot(root, output):
    original = read(root / "opus100" / "summary.csv")
    rebalance = read(root / "ascii_rebalanced" / "opus100" / "summary.csv")
    with plt.rc_context({"font.family": "DejaVu Sans", "svg.fonttype": "none", "axes.spines.top": False,
                         "axes.spines.right": False, "font.size": 10}):
        fig, (full, zoom) = plt.subplots(1, 2, figsize=(11.2, 4.7), sharey=True)
        fig.subplots_adjust(left=0.13, right=0.97, top=0.83, bottom=0.18, wspace=0.15)
        fig.suptitle("Vocabulary protection on OPUS-100 test", fontsize=15, x=0.13, ha="left")
        series(full, original, "broad", LANGUAGES, -0.14, "#ac453f", "s", "Broad vocabulary cut, 6.937%")
        series(full, original, "ascii", LANGUAGES, 0.14, "#19634f", "o", "ASCII-only cut, 6.937%")
        series(zoom, original, "anchor", LANGUAGES, -0.2, "#5d6771", "s", "Decoder only, 5.098%")
        series(zoom, original, "ascii", LANGUAGES, 0, "#19634f", "o", "ASCII-only cut, 6.937%")
        series(zoom, rebalance, "ascii", LANGUAGES, 0.2, "#2f63a2", "^", "ASCII-only with rebalanced decoder, 6.937%")
        for axis in (full, zoom):
            axis.axvline(2.0, linestyle="--", color="#a68a59", linewidth=1, zorder=0)
            axis.grid(axis="x", linestyle=":", linewidth=0.7, alpha=0.6)
            axis.tick_params(axis="y", length=0)
            axis.set_xlabel("Bits per byte change vs. teacher (%)")
            axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), frameon=False, fontsize=8)
        full.set_title("Trade-off across languages", fontsize=11, loc="left")
        zoom.set_title("Detail around the +2% reference line", fontsize=11, loc="left")
        full.set_xlim(0, 50)
        zoom.set_xlim(0, 2.6)
        full.set_yticks(range(len(LANGUAGES)), list(LANGUAGES.values()))
        full.set_ylim(len(LANGUAGES) - 0.6, -0.6)
        fig.savefig(output, bbox_inches="tight", metadata={"Date": None})
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=REPORT)
    parser.add_argument("--output", type=Path, default=REPORT / "opus100_tradeoff.svg")
    opts = parser.parse_args()
    plot(opts.report, opts.output)
