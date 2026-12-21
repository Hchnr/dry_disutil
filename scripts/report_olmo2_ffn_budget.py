"""Pair OLMo 2 FFN widths on existing development and eligible holdout scores."""

import argparse
import json
from pathlib import Path

from report_query_frontier import relative, save

from drydistill.eval_report import read_run


def results(study_path, cohort, is_holdout):
    plan = json.loads(study_path.read_text())
    root = Path(plan["results"] + ("_holdout" if is_holdout else ""))
    alias = Path(plan["candidate"]).name
    meta, observations = read_run(root / cohort / alias)
    if meta["parameters"] != plan["parameters"] or len(observations) != 1:
        raise ValueError(f"Unexpected physical budget or score tasks: {root / cohort / alias}")
    task, rows = next(iter(observations.items()))
    return alias, task, meta, rows


def compare(reference_path, expanded_path):
    reference_plan, expanded = (json.loads(path.read_text()) for path in (reference_path, expanded_path))
    if reference_plan["development"] != expanded["development"] or reference_plan["base"] != expanded["base"]:
        raise ValueError("Unmatched development sets or Q/K base")
    pairs = [(name, False) for name in reference_plan["development"]]
    seal = expanded_path.parent / "holdout/decision.json"
    if seal.exists():
        decision = json.loads(seal.read_text())
        if Path(expanded["candidate"]).name in decision["admitted"]:
            pairs.extend((name, True) for name in decision["cohorts"])
    output = []
    for cohort, holdout in pairs:
        reference, task, truth, base = results(reference_path, cohort, holdout)
        model, actual_task, config, observed = results(expanded_path, cohort, holdout)
        if task != actual_task or any(config[key] != truth[key] for key in ("data", "protocol", "tokenizer_sha256")):
            raise ValueError(f"Unmatched evaluation protocol: {cohort}")
        if [(d["id"], d["tokens"]) for d in base] != [(d["id"], d["tokens"]) for d in observed]:
            raise ValueError(f"Unmatched evaluation inputs: {cohort}")
        ppl, delta, low, high = relative(observed, base)
        output.append({"task": task, "model": model, "reference": reference, "documents": len(observed),
                       "tokens": sum(row["tokens"] for row in observed), "ppl": ppl,
                       "change_percent": delta, "lower": low, "upper": high})
    save(expanded_path.parent / "budget_paired.csv", output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--expanded", type=Path, required=True)
    args = parser.parse_args()
    compare(args.reference, args.expanded)
