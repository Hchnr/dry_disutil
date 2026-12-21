"""Evaluate the fixed ASCII-only deletion repair in English and on new multilingual text."""

import argparse
import json
from pathlib import Path

from olmo_bpe_weight_trim import compare, source_plan
from report_olmo_bpe_joint import scores
from report_query_frontier import save as save_table
from score_olmo_wmt_bpe import evaluate

from drydistill.eval_data import sha256
from drydistill.single_probe import dump


def summarize(args, plan):
    out = args.plan.parent
    scored = {}
    references = {}
    digest = sha256(args.plan)
    for left, right in plan["pairs"]:
        for name in (left, right):
            if name in scored or name in references:
                continue
            if name in plan.get("cached_scores", {}):
                entries = plan["cached_scores"][name]
                references[name] = (scores(Path(entries["path"])), entries["name"])
            else:
                run = json.loads((out / f"{name}.json").read_text())
                if run["plan_sha256"] != digest:
                    raise ValueError(f"Scored arm does not match the plan: {name}")
                scored[name] = run["corpora"]

    def cohort_rows(name, cohort):
        if name in scored:
            return scored[name][cohort]
        records, alias = references[name]
        return records[alias, cohort]

    summary, documents = [], []
    for cohort in plan["corpora"]:
        for arm, records in scored.items():
            documents.extend({"cohort": cohort, "name": arm, **row} for row in records[cohort])
        for arm, ref in plan["pairs"]:
            rows, baseline = cohort_rows(arm, cohort), cohort_rows(ref, cohort)
            bpb, delta, low, high = compare(rows, baseline)
            count, original = (sum(row["tokens"] for row in section) for section in (rows, baseline))
            summary.append({"cohort": cohort, "name": arm, "reference": ref, "documents": len(rows),
                            "bits_per_byte": bpb, "change_percent": delta, "lower": low, "upper": high,
                            "changed_from_original": sum(row.get("changed", False) for row in rows),
                            "tokens": count, "reference_tokens": original, "token_change_percent": 100 * (count / original - 1)})
            print(cohort, arm, ref, delta, low, high, flush=True)
    save_table(out / "summary.csv", summary)
    save_table(out / "per_document.csv", documents)
    passed = all(row["upper"] <= 2 for row in summary if row["name"] == "ascii" and row["reference"] == "teacher")
    anchor = all(row["upper"] <= 2 for row in summary if row["name"] == "ascii" and row["reference"] == "anchor")
    dump(out / "decision.json", {"plan_sha256": digest, "passed_against_dense": passed,
                                "passed_against_anchor": anchor, "local_pass": passed and anchor})


def check_dependency(plan):
    if "prerequisite" in plan:
        receipt = json.loads(Path(plan["prerequisite"]["path"]).read_text())
        if receipt["plan_sha256"] != plan["prerequisite"]["plan_sha256"] or not receipt["local_pass"]:
            raise ValueError("The ASCII-visible model did not qualify on the frozen English development set")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--arm")
    parser.add_argument("--device", default="cuda:2")
    args = parser.parse_args()
    plan = source_plan(args.plan)
    check_dependency(plan)
    if args.arm and args.arm not in plan["models"]:
        raise ValueError("Unknown model arm")
    (evaluate if args.arm else summarize)(args, plan)
