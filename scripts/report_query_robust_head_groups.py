"""Compare the single frozen group-robust Q/K candidate with its original shift54 reference."""

import argparse
import json
from pathlib import Path

from report_query_body_fisher import TASK_DATA
from report_query_ffn_robust_budget import checked
from report_query_frontier import audit_checkpoint, relative, save

from drydistill.eval_data import sha256
from drydistill.eval_report import read_run
from drydistill.single_probe import dump

ALIAS = "historycorrffn2048"


def document_tail(task, teacher, anchor, candidate):
    rows = [(ref["nll"] - truth["nll"], new["nll"] - truth["nll"], truth["tokens"])
            for truth, ref, new in zip(teacher, anchor, candidate, strict=True)]
    rows.sort(key=lambda row: row[0] / row[2], reverse=True)
    all_tokens = sum(row[2] for row in rows)
    payload = []
    for count in (1, 5, 10, len(rows)):
        total = sum(row[2] for row in rows[:count])
        old = sum(row[0] for row in rows[:count])
        new = sum(row[1] for row in rows[:count])
        payload.append({"task": task, "documents": count, "tokens": total, "all_tokens": all_tokens,
                        "anchor_excess_nll": old, "candidate_excess_nll": new,
                        "difference_per_token": (new - old) / total})
    return payload


def report(args):
    plan = json.loads(args.plan.read_text())
    output = args.plan.parent
    scored = Path(plan["outputs"]["development"])
    candidate = Path(plan["outputs"]["artifact"]) / ALIAS
    reference = Path(plan["anchor"])
    for file in ("preconstruction.sha256", "predevelopment.sha256"):
        for line in (scored / file).read_text().splitlines():
            expected, name = line.split(maxsplit=1)
            if sha256(name) != expected:
                raise ValueError(f"A frozen file was changed: {name}")
    artifact = json.loads((candidate / "mapping.json").read_text())
    if artifact["plan_sha256"] != sha256(args.plan) or artifact["template_mapping_sha256"] != plan["anchor_mapping_sha256"]:
        raise ValueError("The exported candidate has different construction inputs")
    if (artifact["unchanged_non_qk_tensors_verified"] != 227 or artifact["teacher_forward_tokens_unique"] != 2048
        or artifact["new_teacher_forwards"] != 1 or not 0 < artifact["swaps"] <= plan["max_swaps"]):
        raise ValueError("Unexpected physical or calibration receipt")
    audit_checkpoint(candidate, artifact, expected_usage=None)
    phase = sha256("src/drydistill/olmo_rope.py")
    development, tail, gate = [], [], {}
    for task, data in TASK_DATA.items():
        baseline, observations = read_run(scored / task / "teacher")
        if baseline["data"][task]["sha256"] != sha256(data) or baseline["protocol"]["olmo_layer_rope"] != phase:
            raise ValueError(f"Changed development cohort or RoPE policy: {task}")
        for file in ("collected.json", f"{task}.jsonl"):
            if sha256(scored / task / "teacher" / file) != sha256(args.reference / task / "teacher" / file):
                raise ValueError(f"Changed original teacher scores: {task}")
        teacher = observations[task]
        old, old_path, old_manifest = checked(args.reference / task, ALIAS, task, baseline, teacher)
        new, new_path, new_manifest = checked(scored / task, ALIAS, task, baseline, teacher)
        if old_path.resolve() != reference.resolve() or new_path.resolve() != candidate.resolve():
            raise ValueError(f"Wrong paired checkpoints in {task}")
        if any(manifest["parameters"] != plan["target_parameters"] for manifest in (old_manifest, new_manifest)):
            raise ValueError(f"A paired checkpoint has an unmatched budget in {task}")
        before, after, direct = relative(old, teacher), relative(new, teacher), relative(new, old)
        for label, (ppl, delta, lower, upper) in zip(("shift54", "candidate", "candidate_vs_shift54"),
                                                      (before, after, direct), strict=True):
            development.append({"task": task, "comparison": label, "ppl": ppl, "change_percent": delta,
                                "ci_low_percent": lower, "ci_high_percent": upper})
        tail.extend(document_tail(task, teacher, old, new))
        gate[task] = {"teacher_upper_percent": after[3], "anchor_upper_percent": direct[3]}
    limits = plan["holdout_gate"]
    eligible = (all(row["teacher_upper_percent"] <= limits["maximum_teacher_relative_ppl_95_upper_percent_both_dev"]
                    for row in gate.values())
                and gate["wiki_pg19_validation"]["anchor_upper_percent"]
                <= limits["maximum_anchor_relative_ppl_95_upper_percent_pg19_dev"]
                and gate["wiki_c4_validation"]["anchor_upper_percent"]
                < limits["strict_anchor_relative_ppl_95_upper_percent_c4_dev"])
    save(output / "development.csv", development)
    save(output / "document_tail.csv", tail)
    dump(output / "development_decision.json", {"advance_to_holdout": eligible, "observed_uppers": gate,
         "holdout_guard": limits, "model_sha256": artifact["model_sha256"],
         "mapping_sha256": sha256(candidate / "mapping.json"), "plan_sha256": sha256(args.plan)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=Path("reports/query_compact/query_group_swaps/plan.json"))
    parser.add_argument("--reference", type=Path, default=Path("results/query_history_cross_ffn_shift54"))
    report(parser.parse_args())
