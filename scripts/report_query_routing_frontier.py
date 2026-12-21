"""Recompute document-paired results for equal-parameter routing experiments."""

import argparse
import csv
import math
from pathlib import Path

import numpy as np

from drydistill.eval_report import interval, paired_ppl, read_run

GROUPS = {
    "correlated": "query_correlated_frontier",
    "module_budget": "query_fisher_ffn",
    "margin": "query_routing_margin",
}


def run(results, output):
    rows = []
    for group, directory in GROUPS.items():
        for task in ("wiki_pg19_validation", "wiki_c4_validation"):
            folder = results / directory / task
            protocol, teacher = read_run(folder / "teacher")
            base = teacher[task]
            counts = {row["id"]: row["tokens"] for row in base}
            with (folder / "summary.csv").open(encoding="utf-8", newline="") as stream:
                models = [row["name"] for row in csv.DictReader(stream) if row["name"] != "teacher"]
            for name in models:
                run, records = read_run(folder / name)
                a = records[task]
                if ({row["id"]: row["tokens"] for row in a} != counts
                        or any(run[k] != protocol[k] for k in ("protocol", "data", "tokenizer_sha256"))
                        or run["parameters"] != 6_860_128_256):
                    raise ValueError(f"Unexpected receipt on {task}/{name}")
                values = paired_ppl(a, base, 10_000, np.random.default_rng(20261218))
                lo, hi = interval(100*(values-1))
                nll = sum(x["nll"] for x in a)
                relative = math.expm1((nll-sum(x["nll"] for x in base))/sum(counts.values()))
                rows.append({"group": group, "task": task, "model": name, "parameters": run["parameters"],
                             "ppl": math.exp(nll/sum(counts.values())), "ppl_change_pct": 100*relative,
                             "ci95_low_pct": lo, "ci95_high_pct": hi})
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--output", type=Path, default=Path("reports/query_compact/routing_frontier.csv"))
    args = parser.parse_args()
    run(args.results, args.output)
