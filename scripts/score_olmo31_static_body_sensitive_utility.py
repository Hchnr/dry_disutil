"""Score the original common-base tasks for the one physically selected sensitive compact."""

import argparse
from pathlib import Path
from unittest.mock import patch

from scripts import olmo31_static_body_first_margin_guard as trial
from scripts import report_olmo31_static_body_sensitive_compact as gate_module
from scripts import score_olmo31_math_forward_qk_utility as reference
from scripts.ifeval_run import sha, verify, write_json


REPORT = trial.REPORT / "original_utility"
RESULT = trial.WORK / "original_utility"
LOCK = REPORT / "protocol.json"
GATE = trial.REPORT / "independent_gates.json"


def freeze():
    plan = trial.freeze()
    with patch.multiple(gate_module, REPORT=trial.REPORT, GATE=GATE, trial=trial):
        gate = gate_module.lock(plan)
    selection = trial.READ(trial.REPORT / "selection.json")
    physical = trial.READ(trial.REPORT / "physical_audit.json")
    if not selection["selected"] or selection["selected"]["parameters_removed"] != physical["parameters_removed"]:
        raise ValueError("Expected the previously selected cold-ready candidate")
    verify(trial.LOCK, physical["protocol_sha256"])
    root = Path(physical["checkpoint"])
    hashes = {n: {"path": str(root / n), "sha256": sha(root / n)} for n in
              ("config.json", "tokenizer.json", "mapping.json", "model.safetensors")}
    if hashes["model.safetensors"]["sha256"] != physical["model_sha256"] or (
            hashes["tokenizer.json"]["sha256"] != plan["tokenizer_sha256"]):
        raise ValueError("The native compact weights or tokenizer differ from qualification")
    old = reference.previous.freeze()
    if old["gate"] != gate["utility"]["inherited_gate"]:
        raise ValueError("The independent common-base quality gate changed")
    sources = (Path(__file__), trial.LOCK, GATE, trial.REPORT / "selection.json", trial.REPORT / "physical_audit.json",
               reference.previous.LOCK, trial.overlay.REPORT / "original_utility" / "protocol.json")
    fixed = {k: old[k] for k in ("datasets", "scorer", "settings", "gate", "reference_outputs")}
    fixed |= {"count": physical["physical_parameters"], "model_paths": {trial.ROLE: str(root)},
              "frozen_files": {trial.ROLE: hashes}, "sources": {str(p): sha(p) for p in sources},
              "scope": "Original 14,256 questions, frozen model, outcomes measured separately from held arithmetic"}
    REPORT.mkdir(parents=True, exist_ok=True)
    if LOCK.exists() and trial.READ(LOCK) != fixed:
        raise ValueError("Common-base utility freeze changed")
    if not LOCK.exists():
        write_json(LOCK, fixed)
    return fixed, old


def compare_static_root(current):
    previous = trial.overlay.REPORT / "original_utility"
    before = trial.READ(previous / "protocol.json")
    original = trial.READ(previous / "scores.json")
    if sha(previous / "protocol.json") != original["protocol_sha256"]:
        raise ValueError("The released joint parent's utility changed")
    previous_raw = trial.overlay.WORK / "original_utility"
    counts = {}
    for task in reference.previous.TASKS:
        am, a = reference.previous.gate.checked_runs(current, RESULT, trial.ROLE, task)
        bm, b = reference.previous.gate.checked_runs(before, previous_raw, "math_forward_static_body_compact", task)
        if am["protocol"] != bm["protocol"] or [(r["id"], r["label"]) for r in a] != [(r["id"], r["label"]) for r in b]:
            raise ValueError("Old joint control uses a different utility fixture")
        pairs = list(zip(a, b, strict=True))
        counts[task] = {"questions": len(pairs), "changed_predictions": sum(x["pred"] != y["pred"] for x,y in pairs),
                        "gains": sum(x["correct"] and not y["correct"] for x,y in pairs),
                        "losses": sum(y["correct"] and not x["correct"] for x,y in pairs)}
    write_json(REPORT / "paired_old_joint_overlay.json", {"protocol_sha256": sha(LOCK),
               "old_qualified_utility_protocol_sha256": original["protocol_sha256"], "tasks": counts})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("run", "report", "freeze"))
    cli.add_argument("--device", choices=("cuda:4", "cuda:5"), default="cuda:4")
    cli.add_argument("--tasks", nargs="+", choices=reference.previous.TASKS, default=reference.previous.TASKS)
    args = cli.parse_args()
    plan, old = freeze()
    with patch.multiple(reference, ROLE=trial.ROLE, REPORT=REPORT, LOCK=LOCK, RESULT=RESULT):
        with patch.multiple(reference.previous, ROLE=trial.ROLE, REPORT=REPORT, LOCK=LOCK, result_path=lambda _: RESULT):
            if args.stage == "run":
                reference.previous.run(plan, args.tasks, args.device)
            elif args.stage == "report":
                reference.previous.report(plan)
        if args.stage == "report":
            reference.compare_dense(plan, old)
            compare_static_root(plan)
        if args.stage == "freeze":
            print(sha(LOCK), flush=True)
