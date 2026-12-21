"""Bind the one registered semantic-guard model to archived paired evaluations."""

import argparse
import json
from pathlib import Path

from olmo_bpe_weight_trim import source_plan

from drydistill.single_export import file_hash
from drydistill.single_probe import dump


def require_local_pass(parent, names):
    for name in names:
        folder = parent / name
        plan, receipt = folder / "plan.json", folder / "decision.json"
        decision = json.loads(receipt.read_text())
        if decision["plan_sha256"] != file_hash(plan) or not decision["local_pass"]:
            raise ValueError(f"The registered earlier stage did not pass: {name}")


def seal(registration, name):
    trial = source_plan(registration)
    stage = trial["stages"][name]
    if trial["admission"]["max_paired_percent_upper"] != 2.0 or trial["admission"]["references"] != ["teacher", "anchor"]:
        raise ValueError("The archived scorer implements the frozen +2% gates against both references")
    require_local_pass(registration.parent, stage["requires"])
    output = registration.parent / name / "plan.json"
    if output.exists():
        raise ValueError("This evaluation was already sealed")

    template = Path(stage["template"])
    if file_hash(template) != stage["template_sha256"]:
        raise ValueError("The original evaluation protocol changed")
    plan = source_plan(template)
    folder = Path(trial["output"])
    record = json.loads((folder / "mapping.json").read_text())
    if record["plan_sha256"] != file_hash(registration) or record["parameters"] != trial["expected_student_parameters"]:
        raise ValueError("The exported candidate does not match the frozen construction")
    files = {path: file_hash(folder / path) for path in
             ("model.safetensors", "merge_graph.json", "visibility.json", "mapping.json", "config.json", "generation_config.json")}
    if (files["model.safetensors"], files["merge_graph.json"], files["visibility.json"]) != (
        record["model_sha256"], record["tokenizer_sha256"], record["visibility_sha256"]
    ):
        raise ValueError("Candidate weights or visible tokenizer changed")
    candidate = {"path": str(folder), "files": files, "encoding": "visibility",
                 "parameters": record["parameters"], "reindexed": True}

    metadata = {path: file_hash(Path(path)) for path in stage["same_budget_sha256"]}
    if metadata != stage["same_budget_sha256"]:
        raise ValueError("The archived same-budget scores changed")
    controls = {arm: {"path": path, "name": "ascii"} for arm, path in stage["same_budget"].items()}
    references = trial["admission"]["references"]
    archived = template.parent / "per_document.csv"
    same_run = {"path": str(archived)}
    previous_cache = plan.get("cached_scores", {})
    baseline = {role: previous_cache.get(role, {**same_run, "name": role}) for role in references}
    if any(entry["path"] not in plan["checksums"] and entry["path"] not in metadata for entry in baseline.values()):
        raise ValueError("A reference must have immutable archived per-document scores")
    plan["models"] = {**{role: plan["models"][role] for role in references}, "ascii": candidate}
    plan["cached_scores"] = {**baseline, **controls}
    plan["pairs"] = [["ascii", role] for role in (*references, *controls)]
    plan["checksums"].update({**metadata, str(registration): file_hash(registration)})
    plan["scope"] = trial.get("scoring_scope", "One pre-registered same-budget lexical and split-cost candidate; references from the exact archived cohorts.")
    plan.pop("prerequisite", None)
    if stage["requires"]:
        earlier = registration.parent / "development"
        plan["prerequisite"] = {"path": str(earlier / "decision.json"), "plan_sha256": file_hash(earlier / "plan.json")}
    output.parent.mkdir(parents=True, exist_ok=True)
    dump(output, plan)
    print(output, file_hash(output), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--stage", required=True, choices=("development", "english_holdout", "opus100"))
    args = parser.parse_args()
    seal(args.plan, args.stage)
