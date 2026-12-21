"""Summarize the frozen BoolQ scores and unnormalized yes/no diagnostics."""

import argparse
import math
from pathlib import Path

import numpy as np
from report_compression_holdout import compare, write_csv
from scipy.stats import rankdata

from drydistill.eval_report import read_run


def describe(labels, odds):
    yes = labels != 0
    p, n = int(yes.sum()), int((~yes).sum())
    ranks = rankdata(odds)
    auc = (ranks[yes].sum() - p * (p + 1) / 2) / (p * n)
    return {
        "raw_yes_rate": float(np.mean(odds > 0)),
        "raw_log_odds_mean": float(odds.mean()),
        "raw_log_odds_median": float(np.median(odds)),
        "raw_yes_no_auc": float(auc),
    }


def report(root, output):
    output.mkdir(parents=True, exist_ok=True)
    summary = []
    task = "boolq_validation"
    for family in ("qwen", "smollm2"):
        groups = {
            name: read_run(root / family / task / name)[1][task] for name in ("teacher", "uniform", "kl")
        }
        teacher = groups["teacher"]
        ids = [(r["id"], r["label"]) for r in teacher]
        labels = np.array([r[1] for r in ids])
        paired = [{"id": key, "label": label} for key, label in ids]
        for name, records in groups.items():
            if [(r["id"], r["label"]) for r in records] != ids:
                raise ValueError(f"BoolQ rows do not match: {family}/{name}")
            odds = np.array([r["log_likelihoods"][1] - r["log_likelihoods"][0] for r in records])
            if not all(math.isfinite(v) for v in odds):
                raise ValueError("non-finite log odds")
            for row, value in zip(paired, odds, strict=True):
                row[name] = float(value)
            result = {
                "model": family,
                "variant": name,
                "questions": len(ids),
                "normalized_accuracy_percent": 100 * float(np.mean([r["correct"] for r in records])),
                "raw_accuracy_percent": 100 * float(np.mean([r["raw_correct"] for r in records])),
                "label_yes_rate": float(labels.mean()),
                "normalized_yes_rate": float(np.mean([r["pred"] for r in records])),
                **describe(labels, odds),
            }
            for baseline in ("teacher", "uniform"):
                candidate = [{"correct": r["raw_correct"]} for r in records]
                reference = [{"correct": r["raw_correct"]} for r in groups[baseline]]
                pp, low, high = compare(task, candidate, reference, 10_000, 20261218)
                result.update(
                    {
                        f"raw_vs_{baseline}_pp": pp,
                        f"raw_vs_{baseline}_lo": low,
                        f"raw_vs_{baseline}_hi": high,
                    }
                )
            summary.append(result)
            print(
                family, name, result["raw_accuracy_percent"], result["raw_yes_rate"], result["raw_yes_no_auc"]
            )
        write_csv(output / f"{family}_boolq_log_odds.csv", paired)
    write_csv(output / "boolq_diagnostics.csv", summary)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("results/v002_benchmark/cross_domain/scores"))
    p.add_argument("--output", type=Path, default=Path("reports/compression_reference/cross_domain"))
    a = p.parse_args()
    report(a.root, a.output)


if __name__ == "__main__":
    main()
