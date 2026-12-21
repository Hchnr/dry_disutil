"""Reuse original utility scores for the length-aligned Math-forward sided checkpoint."""

import argparse
from unittest.mock import patch

from scripts import olmo31_math_forward_length_aligned_qk as trial
from scripts import score_olmo31_math_forward_qk_utility as reference
from scripts.ifeval_run import sha, write_json


REPORT = trial.REPORT / "original_utility"
RESULT = trial.WORK / "original_utility"
LOCK = REPORT / "protocol.json"
ANCHOR = trial.sided.anchor
PREVIOUS = ANCHOR.REPORT / "original_utility"


def compare_anchor(plan):
    earlier = trial.READ(PREVIOUS / "protocol.json")
    certified = trial.READ(PREVIOUS / "scores.json")
    if not certified["all_common_base_gates_pass"] or sha(PREVIOUS / "protocol.json") != certified["protocol_sha256"]:
        raise ValueError("The reference compact parent lost its verified utility")
    compact = ANCHOR.WORK / "original_utility"
    tasks = {}
    for task in reference.previous.TASKS:
        am, a = reference.previous.gate.checked_runs(plan, RESULT, trial.ROLE, task)
        bm, b = reference.previous.gate.checked_runs(earlier, compact, ANCHOR.ROLE, task)
        if am["protocol"] != bm["protocol"] or [(x["id"], x["label"]) for x in a] != [(x["id"], x["label"]) for x in b]:
            raise ValueError(f"Different original test examples for {task}")
        tasks[task] = {"questions": len(a), "changed_predictions": sum(x["pred"] != y["pred"] for x, y in zip(a, b, strict=True)),
                       "lost": sum(y["correct"] and not x["correct"] for x, y in zip(a, b, strict=True)),
                       "gained": sum(x["correct"] and not y["correct"] for x, y in zip(a, b, strict=True)),
                       "baseline_raw_sha256": certified["results"][task]["raw_sha256"]}
    write_json(REPORT / "comparison_to_qualified_compact.json",
               {"protocol_sha256": sha(LOCK), "reference_protocol_sha256": certified["protocol_sha256"], "tasks": tasks})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("run", "report"))
    cli.add_argument("--device", choices=("cuda:4", "cuda:5"), default="cuda:4")
    cli.add_argument("--tasks", nargs="+", choices=reference.previous.TASKS, default=reference.previous.TASKS)
    args = cli.parse_args()
    with patch.multiple(reference, model=trial, ROLE=trial.ROLE, REPORT=REPORT, LOCK=LOCK, RESULT=RESULT):
        plan, dense = reference.freeze()
        with patch.multiple(reference.previous, ROLE=trial.ROLE, REPORT=REPORT, LOCK=LOCK, result_path=lambda _: RESULT):
            if args.stage == "run":
                reference.previous.run(plan, args.tasks, args.device)
            else:
                reference.previous.report(plan)
        if args.stage == "report":
            reference.compare_dense(plan, dense)
            compare_anchor(plan)
