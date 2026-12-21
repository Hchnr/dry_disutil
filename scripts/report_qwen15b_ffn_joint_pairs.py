"""Pair the two matched Qwen students and the earlier nested anchor."""

import argparse
from pathlib import Path

import numpy as np
from report_query_frontier import relative, save
from report_query_quality_gate import checked_runs
from score_qwen15b_ffn_joint_mask import ANCHOR, ARMS, QUALITY_RESULTS, REPORT
from score_qwen15b_tied_tail import read

from drydistill.eval_report import interval, paired_accuracy


def prior_pairs(report):
    previous, current = (Path(read(path / "plan.json")["work"]) / "raw" / "development" for path in (ANCHOR, report))
    from drydistill.eval_report import read_run

    rows = []
    for task in read(report / "plan.json")["development"]:
        a_meta, a_scores = read_run(previous / task / "uniform")
        a = a_scores[task]
        for arm in ARMS:
            b_meta, b_scores = read_run(current / task / arm)
            b = b_scores[task]
            if (any(a_meta[key] != b_meta[key] for key in ("protocol", "data", "tokenizer_sha256"))
                    or [(row["id"], row["tokens"]) for row in a] != [(row["id"], row["tokens"]) for row in b]):
                raise ValueError("Old and new widths are no longer paired on the exact original texts")
            _, delta, lo, hi = relative(b, a)
            rows.append({"task": task, "model": arm, "comparison": "nested_prior_uniform_1.069827",
                         "relative_percent": delta, "lower": lo, "upper": hi})
    save(report / "development/paired_vs_1p070_anchor.csv", rows)


def quality_pairs(report, results):
    formal = report / "general_quality"
    protocol = read(formal / "protocol.json")
    settings = protocol["settings"]
    rng = np.random.default_rng(settings["seed"])
    output, distributions = [], []
    for task in protocol["datasets"]:
        meta_a, a = checked_runs(protocol, results, "uniform", task)
        meta_b, b = checked_runs(protocol, results, "joint", task)
        if (meta_a["protocol"] != meta_b["protocol"] or meta_a["parameters"] != meta_b["parameters"]
                or [(r["id"], r.get("label"), r["tokens"]) for r in a] != [(r["id"], r.get("label"), r["tokens"]) for r in b]):
            raise ValueError("Different label, token, or protocol in equal-budget quality comparison")
        if task == "wiki_test":
            _, delta, lower, upper = relative(b, a)
            unit = "ppl_relative_percent"
        else:
            aa, bb = ([row["correct"] for row in values] for values in (a, b))
            draws = paired_accuracy(bb, aa, settings["paired_bootstrap"], rng)
            lower, upper = interval(draws)
            delta = float(100 * (np.mean(bb) - np.mean(aa)))
            distributions.append((delta, draws))
            unit = "accuracy_pp"
        output.append({"task": task, "reference": "uniform", "candidate": "joint", "unit": unit,
                       "delta": delta, "lower": lower, "upper": upper, "items": len(a)})
    deltas, samples = zip(*distributions, strict=True)
    low, high = interval(np.mean(samples, axis=0))
    output.append({"task": "accuracy_macro", "reference": "uniform", "candidate": "joint", "unit": "accuracy_pp",
                   "delta": float(np.mean(deltas)), "lower": low, "upper": high,
                   "items": sum(row["items"] for row in output if row["task"] != "wiki_test")})
    save(formal / "paired_same_budget.csv", output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=REPORT)
    parser.add_argument("--quality-results", type=Path, default=QUALITY_RESULTS)
    parser.add_argument("--development-only", action="store_true")
    args = parser.parse_args()
    prior_pairs(args.report)
    if not args.development_only:
        quality_pairs(args.report, args.quality_results)
