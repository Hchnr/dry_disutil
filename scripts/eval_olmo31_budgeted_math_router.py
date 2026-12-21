"""Score admitted Code-anchored Math routes on the frozen untouched external panel."""

import argparse
from unittest.mock import patch

from scripts import eval_olmo31_budgeted_teacher_router as evaluation
from scripts import olmo31_budgeted_math_router as exp

LOCK = exp.REPORT / "independent_runtime.json"


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("freeze", "run", "summarize"))
    cli.add_argument("--device", default="cuda:4")
    cli.add_argument("--roles", nargs="+", default=evaluation.evaluator.ROLES, choices=evaluation.evaluator.ROLES)
    args = cli.parse_args()
    plan = exp.freeze()
    with patch.multiple(evaluation, exp=exp, LOCK=LOCK):
        record = evaluation.freeze(plan)
        print("Code-anchored Math router independent lock", exp.io.sha(LOCK), record["panel_sha256"], flush=True)
        if args.action != "freeze":
            evaluation.execute(plan, args.device, args.roles, args.action == "summarize")
