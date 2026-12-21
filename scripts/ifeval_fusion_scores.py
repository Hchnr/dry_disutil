"""Compare the same-size code/IF control on the frozen paired diagnostics."""

import argparse
import json
from contextlib import chdir
from pathlib import Path

import numpy as np

from drydistill.generation_report import read_scores
from scripts.ifeval_compare import read
from scripts.ifeval_run import REPORTS, write_table

DONORS = ("olmo-code", "olmo-if")
CONTROL = "code-if-mean"
SHUFFLED_CONTROL = "code-if-columns-shuffled"
CODING_ROOT = Path("results/ifeval_fusion/coding_diagnostic")


def make_report(names):
    keys = json.loads((REPORTS / "ifeval_diag_split.json").read_text())["diagnostic"]
    direct = read(REPORTS / "ifeval_direct_diag_per_item.csv", keys)
    published = read(REPORTS / "ifeval_diag_per_item.csv", keys)
    with chdir(CODING_ROOT):
        coding, _ = read_scores(Path("results/generation"), names, "diag")
    scores = {name: {t: x[i] for t, x in coding.items()} for i, name in enumerate(names)}
    for name in names:
        scores[name]["ifeval_direct"] = [direct[name][k]["strict"] for k in keys]
        scores[name]["ifeval_prefill_raw"] = [published[name][k]["raw_strict"] for k in keys]
    results = []
    for task in scores[names[0]]:
        for name in names:
            a = np.asarray(scores[name][task], dtype=np.int8)
            rng = np.random.default_rng(20261218)
            draws = rng.integers(len(a), size=(10000, len(a)))
            row = {"task": task, "model": name, "correct": int(a.sum()), "prompts": len(a)}
            for ref in DONORS:
                b = np.asarray(scores[ref][task], dtype=np.int8)
                delta = a - b
                lo, hi = np.percentile(100 * delta[draws].mean(axis=1), [2.5, 97.5])
                row |= {
                    f"vs_{ref}_pp": 100 * delta.mean(),
                    f"vs_{ref}_95_low_pp": lo,
                    f"vs_{ref}_95_high_pp": hi,
                    f"only_model_correct_vs_{ref}": int((delta == 1).sum()),
                    f"only_reference_correct_vs_{ref}": int((delta == -1).sum()),
                }
            results.append(row)
    rng = np.random.default_rng(20261218)
    points, draw_arrays = [], []
    # Equal benchmark weights define an exploratory diagnostic summary.
    for task in ("gsm_diag", "mbpp_diag", "ifeval_direct"):
        values = np.array([scores[name][task] for name in names], dtype=np.float64)
        count = values.shape[1]
        ids = rng.integers(count, size=(10000, count))
        points.append(100 * values.mean(axis=1))
        draw_arrays.append(100 * values[:, ids].mean(axis=2))
    point = np.mean(points, axis=0)
    draws = np.mean(draw_arrays, axis=0)
    best = [names.index(name) for name in DONORS]
    controls = {alias: names.index(alias) for alias in (CONTROL, SHUFFLED_CONTROL) if alias in names}
    macro = []
    for i, name in enumerate(names):
        diff = draws[i] - draws[best].max(0)
        low, high = np.percentile(diff, [2.5, 97.5])
        row = {
            "model": name,
            "math_code_if_equal_weight": point[i],
            "vs_best_donor_pp": point[i] - point[best].max(),
            "vs_best_donor_95_low_pp": low,
            "vs_best_donor_95_high_pp": high,
        }
        for alias, baseline in controls.items():
            label = "mean" if alias == CONTROL else "shuffled_columns"
            lo, hi = np.percentile(draws[i] - draws[baseline], [2.5, 97.5])
            row |= {
                f"vs_{label}_pp": point[i] - point[baseline],
                f"vs_{label}_95_low_pp": lo,
                f"vs_{label}_95_high_pp": hi,
            }
        macro.append(row)
    return results, macro


def item_report(names, workspace=CODING_ROOT):
    with chdir(workspace):
        root = Path("results/generation")
        read_scores(root, names, "diag")
        rows = []
        for name in names:
            records = (root / name / "diag.jsonl").read_text().splitlines()
            for line in records:
                row = json.loads(line)
                rows.append(
                    {
                        "model": name,
                        "task": row["task"],
                        "id": row["id"],
                        "correct": row["correct"],
                        "tokens": row["tokens"],
                        "finish": row["finish"],
                        "marked_math_answer": row.get("has_marker", ""),
                        "code_verdict": row.get("verdict", ""),
                    }
                )
    return sorted(rows, key=lambda r: (r["task"], r["id"], r["model"]))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--teachers-only", action="store_true", help="allow reporting before the fusion is scored")
    p.add_argument("--items-only", action="store_true", help="write item records without changing scores")
    p.add_argument(
        "--extra", nargs="+", default=[], help="include additional frozen diagnostic merge aliases"
    )
    args = p.parse_args()
    names = ["olmo-base", "olmo-math", *DONORS]
    if not args.teachers_only:
        names.append(CONTROL)
    names.extend(args.extra)
    if args.items_only:
        write_table(REPORTS / "ifeval_fusion_coding_diag_per_item.csv", item_report(names))
        return
    rows, macro = make_report(names)
    write_table(REPORTS / "ifeval_fusion_diagnostic.csv", rows)
    write_table(REPORTS / "ifeval_fusion_macro.csv", macro)
    for row in rows:
        print(row["task"], row["model"], row["correct"], "/", row["prompts"])


if __name__ == "__main__":
    main()
