"""Pair the two frozen IFEval diagnostic prompt variants by original item key."""

import csv
import json
from itertools import combinations

import numpy as np

from scripts.ifeval_run import REPORTS, write_table

METRICS = ("strict", "loose", "raw_strict", "raw_loose", "closed_think", "at_limit")


def read(path, keys):
    models = {}
    with path.open(encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            key = int(row["key"])
            tips = models.setdefault(row["model"], {})
            if key in tips:
                raise ValueError(f"duplicate IFEval key {key} in {path}")
            tips[key] = {
                k: (row["finish"] == "length" if k == "at_limit" else row[k] == "True") for k in METRICS
            }
    if any(set(tips) != set(keys) for tips in models.values()):
        raise ValueError(f"unpaired IFEval data in {path}")
    return models


def main():
    keys = json.loads((REPORTS / "ifeval_diag_split.json").read_text())["diagnostic"]
    with_think = read(REPORTS / "ifeval_diag_per_item.csv", keys)
    direct = read(REPORTS / "ifeval_direct_diag_per_item.csv", keys)
    rng = np.random.default_rng(20261218)
    draws = rng.integers(len(keys), size=(10000, len(keys)))
    result = []
    for name in sorted(with_think.keys() & direct.keys()):
        for metric in METRICS:
            a = np.array([with_think[name][key][metric] for key in keys], dtype=np.int8)
            b = np.array([direct[name][key][metric] for key in keys], dtype=np.int8)
            delta = b - a
            low, high = np.percentile(100 * delta[draws].mean(axis=1), [2.5, 97.5])
            result.append(
                {
                    "model": name,
                    "metric": metric,
                    "prompts": len(keys),
                    "published_template": int(a.sum()),
                    "direct": int(b.sum()),
                    "diff_pp": 100 * delta.mean(),
                    "paired_95_low_pp": low,
                    "paired_95_high_pp": high,
                }
            )
    if not result:
        raise ValueError("no paired IFEval runs")
    write_table(REPORTS / "ifeval_protocol_comparison.csv", result)
    coverage = []
    for variant, models, metrics in (
        ("published", with_think, ("raw_strict",)),
        ("direct", direct, ("strict", "raw_strict")),
    ):
        teachers = sorted(name for name in models if name.startswith("olmo-"))
        for a, b in combinations(teachers, 2):
            for metric in metrics:
                rows = [(models[a][key][metric], models[b][key][metric]) for key in keys]
                counts = {
                    pattern: rows.count(pattern)
                    for pattern in ((True, True), (True, False), (False, True), (False, False))
                }
                coverage.append(
                    {
                        "variant": variant,
                        "metric": metric,
                        "left": a,
                        "right": b,
                        "both_correct": counts[True, True],
                        "only_left_correct": counts[True, False],
                        "only_right_correct": counts[False, True],
                        "neither_correct": counts[False, False],
                        "union_correct": len(keys) - counts[False, False],
                    }
                )
    if coverage:
        write_table(REPORTS / "ifeval_teacher_coverage.csv", coverage)


if __name__ == "__main__":
    main()
