"""Measure combined decoder and BPE trimming against the same dense teacher."""

import argparse
import csv
import json
from pathlib import Path

from olmo_bpe_weight_trim import ARMS, compare, source_plan
from report_query_frontier import save

from drydistill.eval_data import sha256
from drydistill.single_probe import dump


def scores(path):
    groups = {}
    with path.open(encoding="utf8", newline="") as file:
        for row in csv.DictReader(file):
            groups.setdefault((row["name"], row["cohort"]), []).append(
                {"id": row["id"], "tokens": int(row["tokens"]), "bytes": int(row["bytes"]), "nll": float(row["nll"])})
    return groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("stage", choices=("development", "holdout"))
    args = parser.parse_args()
    plan = source_plan(args.plan)
    out = args.plan.parent
    dense_plan = Path(plan["dense_reference_plan"])
    dense = json.loads(dense_plan.read_text())
    if (dense[args.stage] != plan[args.stage] or dense["byte_limit"] != plan["byte_limit"]
            or dense["context"] != plan["context"] or dense["input_rule"] != plan["input_rule"]):
        raise ValueError("The experiments did not use the same raw UTF-8 scoring protocol")
    if sha256(Path(dense["teacher"]) / "tokenizer.json") != sha256(Path(plan["teacher"]) / "tokenizer.json"):
        raise ValueError("The original tokenizer must agree with the pretrimmed anchor")
    control = scores(dense_plan.parent / f"{args.stage}_per_document.csv")
    cases = scores(out / f"{args.stage}_per_document.csv")
    scored = json.loads((out / f"{args.stage}_decision.json").read_text())
    if scored["plan_sha256"] != sha256(args.plan):
        raise ValueError("The joint scoring run did not use the registered plan")
    rows = []
    for cohort in plan[args.stage]:
        tags = ("teacher", *ARMS) if args.stage == "development" else ("teacher", "weight")
        for tag in tags:
            current = cases[tag, cohort]
            bits, change, low, high = compare(current, control["teacher", cohort])
            rows.append({"cohort": cohort, "name": "decoder_anchor" if tag == "teacher" else tag,
                         "reference": "dense_teacher", "bits_per_byte": bits, "change_percent": change,
                         "lower": low, "upper": high, "documents": len(current)})
    admitted = scored["admitted"] and all(row["upper"] <= 2 for row in rows if row["name"] == "weight")
    save(out / f"{args.stage}_vs_dense.csv", rows)
    dump(out / f"{args.stage}_vs_dense_decision.json", {
        "admitted": admitted, "plan_sha256": sha256(args.plan), "dense_reference_plan_sha256": sha256(dense_plan),
        "joint_scores_sha256": sha256(out / f"{args.stage}_per_document.csv"),
        "dense_scores_sha256": sha256(dense_plan.parent / f"{args.stage}_per_document.csv"),
    })
    print("pass against dense teacher:", admitted, flush=True)


if __name__ == "__main__":
    main()
