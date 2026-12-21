"""Open the registered long cohorts only after the same context-risk model passes all short gates."""

import argparse
import json
from pathlib import Path

from olmo_bpe_weight_trim import source_plan
from seal_olmo_bpe_semantic_guard import require_local_pass

from drydistill.single_export import file_hash
from drydistill.single_probe import dump


def admitted_model(registration):
    trial = source_plan(registration)
    labels = trial["admission"]["long_and_general_gate"]["requires"]
    require_local_pass(registration.parent, labels)
    source = Path(trial["output"])
    candidate = json.loads((source / "mapping.json").read_text())
    if candidate["plan_sha256"] != file_hash(registration) or candidate["parameters"] != trial["expected_student_parameters"]:
        raise ValueError("The long-cohort model changed from the registered construction")
    sealed = {}
    for label in labels:
        folder = registration.parent / label
        stage = json.loads((folder / "plan.json").read_text())
        short = stage["models"]["ascii"]
        if (short["path"], short["parameters"], short["files"]["model.safetensors"]) != (
            str(source), candidate["parameters"], candidate["model_sha256"]
        ):
            raise ValueError("The short gates omitted or substituted the registered candidate")
        sealed.update({str(folder / name): file_hash(folder / name) for name in ("plan.json", "decision.json")})
    return trial, source, candidate, sealed


def seal(registration):
    spec, source, candidate, checked = admitted_model(registration)
    template = spec["admission"]["long_and_general_gate"]
    long = Path(template["long_input_protocol"])
    if file_hash(long) != template["long_input_protocol_sha256"]:
        raise ValueError("The original raw-byte long evaluation changed")
    plan = source_plan(long)
    output = registration.parent / "extended"
    if output.exists():
        raise ValueError("The long evaluation was already sealed")
    weights = {name: file_hash(source / name) for name in plan["weights"]}
    if (weights["model.safetensors"], weights["merge_graph.json"], weights["visibility.json"]) != (
        candidate["model_sha256"], candidate["tokenizer_sha256"], candidate["visibility_sha256"]
    ):
        raise ValueError("The approved model or graph mapping changed")
    output.mkdir(parents=True)
    decision = output / "admission.json"
    dump(decision, {"selected": "context_risk", "trial_sha256": file_hash(registration),
                    "physical_model_sha256": candidate["model_sha256"], "prerequisites": checked})
    plan.update({"candidate_name": "context_risk", "holdout_decision": str(decision),
                 "checkpoint": str(source), "weights": weights})
    plan["checksums"].update({**checked, str(decision): file_hash(decision), str(registration): file_hash(registration),
                              str(long): file_hash(long), str(Path(__file__).resolve()): file_hash(Path(__file__))})
    dump(output / "plan.json", plan)
    print(output / "plan.json", file_hash(output / "plan.json"), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    args = parser.parse_args()
    seal(args.plan)
