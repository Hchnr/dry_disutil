"""Verify paired reasoning-prefill logs and publish only scores and usage."""

import argparse
import json
from pathlib import Path

from graft_math_prefill import paired_delta
from report_query_frontier import save

from drydistill.eval_data import sha256


def run(roots, output):
    rows, paired, claims = [], [], {}
    for label, root in roots.items():
        protocol = root / "protocol.json"
        summary = json.loads((root / "summary.json").read_text())
        if sha256(protocol) != summary["protocol_sha256"]:
            raise ValueError(f"Prefill protocol changed for {label}")
        plan = json.loads(protocol.read_text())
        claims[label] = {"protocol": plan, "protocol_sha256": summary["protocol_sha256"]}
        measurements, ids = {}, None
        for name, scores in summary["results"].items():
            model, variant = name.split("/")
            log = root / f"{model}_{variant}.jsonl"
            if sha256(log) != scores["answer_sha256"]:
                raise ValueError(f"Prefill outputs changed for {name}")
            records = [json.loads(line) for line in log.read_text().splitlines()]
            items = {row["id"]: row for row in records}
            if ids is None:
                ids = sorted(items)
                if plan.get("ids") and ids != sorted(plan["ids"]):
                    raise ValueError("Results differ from the preselected math cohort")
            prefix_count = len(plan["pretokenized_prefill_ids"][variant])
            if (sorted(items) != ids or len(items) != len(records) or len(items) != scores["questions"]
                    or any(row["tokens"] + prefix_count > plan["fixed_total_completion_tokens"]
                           for row in items.values())):
                raise ValueError(f"Unpaired outputs or token-budget violation: {name}")
            measurements[model, variant] = [items[i]["correct"] for i in ids]
            if sum(measurements[model, variant]) != scores["correct"]:
                raise ValueError(f"Unreproducible reported count for {name}")
            rows.append({"cohort": label, "model": model, "prefill": variant, "questions": len(ids),
                         "correct": scores["correct"], "median_generated_tokens": scores["median_generated_tokens"],
                         "prefilled_tokens": prefix_count, "generated_8_or_less": scores["generated_8_or_less"],
                         "length_limit": scores["length_limit"], "answer_sha256": scores["answer_sha256"]})
        for model in sorted({key[0] for key in measurements}):
            for baseline in ("original", "neutral"):
                paired.append({"cohort": label, "model": model, "prefill": "reason",
                               "reference_model": model, "reference_prefill": baseline,
                               **paired_delta(measurements[model, baseline], measurements[model, "reason"])})
        for teacher in ("olmo-code", "olmo-if"):
            graft = "code-if-graft-contiguous"
            if (teacher, "reason") in measurements and (graft, "reason") in measurements:
                paired.append({"cohort": label, "model": graft, "prefill": "reason",
                               "reference_model": teacher, "reference_prefill": "reason",
                               **paired_delta(measurements[teacher, "reason"], measurements[graft, "reason"])})
    output.mkdir(parents=True, exist_ok=True)
    save(output / "scores.csv", rows)
    save(output / "paired.csv", paired)
    (output / "protocols.json").write_text(json.dumps(claims, indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--diagnostic", type=Path, default=Path("results/ifeval_fusion/graft_math_prefill"))
    parser.add_argument("--replication", type=Path)
    parser.add_argument("--output", type=Path, default=Path("reports/delta_geometry/graft_math_prefill"))
    args = parser.parse_args()
    cohorts = {"diagnostic32": args.diagnostic}
    if args.replication:
        cohorts["gsm8k128"] = args.replication
    run(cohorts, args.output)
