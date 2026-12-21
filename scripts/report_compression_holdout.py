"""Publish paired comparisons and sufficient per-item scores for the frozen holdout."""

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

from drydistill.eval_report import interval, paired_accuracy, paired_ppl, read_run


def write_csv(path, rows):
    with path.open("w", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def measure(task, rows):
    if task.startswith("wiki_"):
        return math.exp(sum(row["nll"] for row in rows) / sum(row["tokens"] for row in rows))
    return 100 * np.mean([row["correct"] for row in rows])


def compare(task, student, reference, draws, seed):
    rng = np.random.default_rng(seed)
    if task.startswith("wiki_"):
        low, high = interval(paired_ppl(student, reference, draws, rng))
        return measure(task, student) / measure(task, reference), low, high
    low, high = interval(
        paired_accuracy([r["correct"] for r in student], [r["correct"] for r in reference], draws, rng)
    )
    return measure(task, student) - measure(task, reference), low, high


def report(protocol, root, output):
    output.mkdir(parents=True, exist_ok=True)
    summary = []
    for family, models in protocol["models"].items():
        for task, data in protocol["datasets"].items():
            runs = {name: read_run(root / family / task / name) for name in models}
            teacher_meta, teacher_data = runs["teacher"]
            teacher = teacher_data[task]
            is_nll = task.startswith("wiki_")
            paired = [{"id": r["id"], **({"tokens": r["tokens"]} if is_nll else {})} for r in teacher]
            for name, (meta, records) in runs.items():
                current = records[task]
                if (
                    len(current) != data["items"]
                    or meta["data"][task]["sha256"] != data["sha256"]
                    or any(meta[k] != teacher_meta[k] for k in ("protocol", "tokenizer_sha256", "data"))
                    or [r["id"] for r in current] != [r["id"] for r in teacher]
                ):
                    raise ValueError(f"unpaired or incomplete holdout {family}/{task}/{name}")
                if name != "teacher" and meta["parameters"] != runs["uniform"][0]["parameters"]:
                    raise ValueError("compressed model budgets differ")
                for left, right in zip(paired, current, strict=True):
                    left[name] = right["nll" if is_nll else "correct"]
                row = {
                    "family": family,
                    "task": task,
                    "variant": name,
                    "items": len(current),
                    "parameters": meta["parameters"],
                    "metric": "ppl" if is_nll else "accuracy_percent",
                    "score": measure(task, current),
                    "paired_scale": "ratio" if is_nll else "percentage_points",
                }
                for baseline in ("teacher", "uniform"):
                    point, low, high = compare(
                        task,
                        current,
                        runs[baseline][1][task],
                        protocol["scoring"]["bootstrap_replicates"],
                        protocol["scoring"]["paired_bootstrap_seed"],
                    )
                    row.update({f"vs_{baseline}": point, f"vs_{baseline}_lo": low, f"vs_{baseline}_hi": high})
                summary.append(row)
                print(f"{family} {task} {name}: {row['score']:.5f}, vs uniform {row['vs_uniform']:+.5f}")
            write_csv(output / f"{family}_{task}_paired.csv", paired)
    write_csv(output / "holdout.csv", summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/compression_holdout.json"))
    parser.add_argument("--root", type=Path, default=Path("results/v002_benchmark/holdout"))
    parser.add_argument("--output", type=Path, default=Path("reports/compression_reference"))
    args = parser.parse_args()
    report(json.loads(args.config.read_text()), args.root, args.output)


if __name__ == "__main__":
    main()
