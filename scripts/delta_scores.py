"""Use the frozen first-round scorer to compare BF16 rounding controls."""

import argparse
import json
import os
from pathlib import Path

from drydistill.eval_report import metrics, read_run
from drydistill.generation_report import compare, read_scores, write_csv

MODELS = ["olmo-base", "olmo-math", "olmo-code", "mean", "delta-stochastic-mean", "delta-round-mean"]


def report(args):
    out = args.output.resolve()
    research = args.research.resolve()
    baseline = Path("results/eval/f").resolve()
    if args.mode == "general":
        paths = [(research / "eval/f" if name.startswith("delta-") else baseline) / name for name in MODELS]
        runs = [read_run(path) for path in paths]
        rows = [
            {**metrics(run, baseline_run), "reference": MODELS[index]}
            for index, baseline_run in ((3, runs[3]), (0, runs[0]), (4, runs[4]))
            for run in runs
        ]
    else:
        os.chdir(research / "evaluation")
        raw, extra = read_scores(Path("results/generation"), MODELS, args.mode)
        protocol = json.loads(Path("configs/generation.json").read_text())
        rows = compare(
            MODELS,
            raw,
            protocol["bootstrap"],
            protocol["seed"],
            ["mean", "delta-stochastic-mean", "olmo-base"],
        )
        for row in rows:
            row.update(extra[row["name"]])
    write_csv(out / f"{args.mode}.csv", rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--research", type=Path, default=Path("results/delta_geometry"))
    parser.add_argument("--output", type=Path, default=Path("reports/delta_geometry"))
    parser.add_argument("mode", choices=["diag", "formal", "general"])
    args = parser.parse_args()
    report(args)


if __name__ == "__main__":
    main()
