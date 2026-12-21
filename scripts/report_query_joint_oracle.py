"""Summarize paired development effects of restoring normalization, Q/K, and FFN."""

import argparse
import json
from pathlib import Path

import numpy as np
from report_query_body_fisher import TASK_DATA
from report_query_frontier import relative, save

from drydistill.eval_data import read_jsonl, sha256
from drydistill.eval_report import read_run
from drydistill.single_probe import dump


def interaction(raw):
    """Use additive NLL to isolate the part beyond the two individual removals."""
    sums = {name: np.array([row["nll"] for row in rows]) for name, rows in raw.items()}
    delta = sums["joint"] + sums["teacher"] - sums["qk_only"] - sums["ffn_only"]
    tokens = np.array([row["tokens"] for row in raw["joint"]])
    choice = np.random.default_rng(20261218).integers(len(tokens), size=(10_000, len(tokens)))
    point = 100 * np.expm1(delta.sum() / tokens.sum())
    lo, hi = 100 * np.expm1(np.quantile(delta[choice].sum(1) / tokens[choice].sum(1), [0.025, 0.975]))
    return point, lo, hi


def teacher_subgroups(task, raw):
    teacher = raw["teacher"]
    order = sorted(range(len(teacher)), key=lambda i: teacher[i]["nll"] / teacher[i]["tokens"])
    cut = len(teacher) // 4
    for cohort, ids in (("lowest_teacher_ppl_quarter", order[:cut]), ("remaining_documents", order[cut:])):
        ref = [teacher[i] for i in ids]
        for name in ("joint", "qk_only", "ffn_only"):
            _ppl, point, lower, upper = relative([raw[name][i] for i in ids], ref)
            yield {"task": task, "cohort": cohort, "method": name, "documents": len(ids),
                   "percent": point, "low": lower, "high": upper}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=Path("reports/query_compact/joint_oracle"))
    parser.add_argument("--results", type=Path, default=Path("results/query_joint_oracle"))
    parser.add_argument("--reference", type=Path, default=Path("results/query_history_cross_ffn_shift54"))
    args = parser.parse_args()
    plan = args.report / "plan.json"
    expected_checkpoint = json.loads(plan.read_text())["student_model_sha256"]
    results, documents, groups, provenance = [], [], [], {}
    for task in TASK_DATA:
        folder = args.results / task
        run = json.loads((folder / "run.json").read_text())
        if run["plan_sha256"] != sha256(plan) or run["student_model_sha256"] != expected_checkpoint:
            raise ValueError(f"Wrong intervention plan or checkpoint for {task}")
        provenance[task] = run
        raw = {}
        for name, digest in run["intervention_files"].items():
            file = folder / f"{name}.jsonl"
            if sha256(file) != digest:
                raise ValueError(f"Changed scored rows: {file}")
            raw[name] = list(read_jsonl(file))
        for label, alias in (("teacher", "teacher"), ("joint", "historycorrffn2048")):
            metadata, rows = read_run(args.reference / task / alias)
            if metadata["protocol"] != run["protocol"] or metadata["data"][task] != run["data"]:
                raise ValueError(f"Unmatched evaluation protocol: {task}/{alias}")
            raw[label] = rows[task]
        for items in zip(*raw.values(), strict=True):
            if len({(item["id"], item["tokens"]) for item in items}) != 1:
                raise ValueError(f"Unpaired intervention rows: {task}")
            documents.append({"task": task, "document": items[0]["id"], "tokens": items[0]["tokens"],
                              **{key: row["nll"] for key, row in zip(raw, items, strict=True)}})
        for label, key, reference in (("joint_vs_teacher", "joint", "teacher"),
                                      ("restore_denominator", "original_denominator", "joint"),
                                      ("only_qk_vs_teacher", "qk_only", "teacher"),
                                      ("only_ffn_vs_teacher", "ffn_only", "teacher"),
                                      ("removed_qk_coordinates_at_teacher_rms", "original_denominator", "ffn_only")):
            ppl, point, lower, upper = relative(raw[key], raw[reference])
            results.append({"task": task, "contrast": label, "ppl": ppl, "percent": point, "low": lower, "high": upper})
        point, lower, upper = interaction(raw)
        results.append({"task": task, "contrast": "qk_ffn_interaction", "ppl": "", "percent": point,
                        "low": lower, "high": upper})
        groups.extend(teacher_subgroups(task, raw))
    save(args.report / "contrasts.csv", results)
    save(args.report / "per_document.csv", documents)
    save(args.report / "teacher_ppl_groups.csv", groups)
    dump(args.report / "scoring.json", provenance)


if __name__ == "__main__":
    main()
