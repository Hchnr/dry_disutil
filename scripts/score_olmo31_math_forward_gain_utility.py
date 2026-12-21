"""Apply the original common-base utility gate to the approximate Math-forward transfer."""

import argparse
from unittest.mock import patch

from scripts import olmo31_math_forward_gain_transfer as trial
from scripts import score_olmo31_math_forward_qk_utility as reuse
from scripts.ifeval_run import sha, write_json


REPORT = trial.REPORT / "original_utility"
RESULT = trial.WORK / "original_utility"
LOCK = REPORT / "protocol.json"


def reference_exact(plan):
    root = trial.exact.REPORT / "original_utility"
    scores = trial.READ(root / "scores.json")
    target = trial.READ(root / "protocol.json")
    if scores["protocol_sha256"] != sha(root / "protocol.json") or not scores["all_common_base_gates_pass"]:
        raise ValueError("The exact-scope quality anchor was not verified")
    exact_results = trial.exact.WORK / "original_utility"
    tasks = {}
    for task in reuse.previous.TASKS:
        candidate, a = reuse.previous.gate.checked_runs(plan, RESULT, trial.ROLE, task)
        teacher, b = reuse.previous.gate.checked_runs(target, exact_results, trial.exact.ROLE, task)
        if candidate["protocol"] != teacher["protocol"] or [(x["id"], x["label"]) for x in a] != [(x["id"], x["label"]) for x in b]:
            raise ValueError("Mismatched common utility questions")
        pairs = list(zip(a, b, strict=True))
        tasks[task] = {"items": len(a), "changed_predictions": sum(x["pred"] != y["pred"] for x, y in pairs),
                       "lost": sum(y["correct"] and not x["correct"] for x, y in pairs),
                       "gained": sum(x["correct"] and not y["correct"] for x, y in pairs),
                       "anchor_raw_sha256": scores["results"][task]["raw_sha256"]}
    write_json(REPORT / "paired_prior_exact.json", {"protocol_sha256": sha(LOCK),
               "exact_scope_utility_sha256": scores["protocol_sha256"], "tasks": tasks})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("run", "report"))
    cli.add_argument("--device", choices=("cuda:4", "cuda:5"), default="cuda:4")
    cli.add_argument("--tasks", nargs="+", choices=reuse.previous.TASKS, default=reuse.previous.TASKS)
    args = cli.parse_args()
    with patch.multiple(reuse, model=trial, ROLE=trial.ROLE, REPORT=REPORT, LOCK=LOCK, RESULT=RESULT):
        plan, dense = reuse.freeze()
        with patch.multiple(reuse.previous, ROLE=trial.ROLE, REPORT=REPORT, LOCK=LOCK, result_path=lambda _: RESULT):
            if args.stage == "run":
                reuse.previous.run(plan, args.tasks, args.device)
            else:
                reuse.previous.report(plan)
        if args.stage == "report":
            reuse.compare_dense(plan, dense)
            reference_exact(plan)
