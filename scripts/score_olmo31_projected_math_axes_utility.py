"""Score only the frozen projected compact on the original common utility."""

import argparse
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from scripts import fit_olmo31_projected_math_axes as fit
from scripts import score_olmo31_program_competition_guard_utility as scorer
from scripts.ifeval_run import sha

ROLE = f"{fit.ROLE}_compact"
ARTIFACT = fit.REPORT / fit.ROLE
REPORT = ARTIFACT / "original_utility"
WORK = fit.WORK / fit.ROLE / "original_utility"
LOCK = REPORT / "protocol.json"


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("freeze", "run", "report"))
    cli.add_argument("--cohort", choices=tuple(scorer.COHORTS))
    cli.add_argument("--gpu", type=int, choices=(0, 1))
    args = cli.parse_args()
    previous, pair, old = scorer.REUSE, scorer.PAIR, scorer.existing
    with patch.multiple(
        scorer,
        ROLE=ROLE,
        DENSE_ROLE=fit.ROLE,
        STUDY=fit.REPORT,
        ARTIFACT=ARTIFACT,
        REPORT=REPORT,
        RESULT=WORK,
        LOCK=LOCK,
        __file__=str(Path(__file__).resolve()),
    ):
        plan, control = scorer.freeze()
    with patch.multiple(previous, ROLE=ROLE, REPORT=REPORT, LOCK=LOCK, result_path=lambda _: WORK):
        if args.stage == "run":
            if args.cohort is None or args.gpu is None:
                cli.error("The run requires an assigned GPU and one frozen cohort")
            previous.run(plan, scorer.COHORTS[args.cohort], f"cuda:{args.gpu}")
        elif args.stage == "report":
            previous.report(plan)
        else:
            print(sha(LOCK), plan["physical_model_sha256"], flush=True)
    if args.stage == "report":
        reference = SimpleNamespace(RESULT=old.RESULT, LOCK=old.LOCK, trial=SimpleNamespace(ROLE=old.ROLE))
        with patch.multiple(
            pair,
            transfer=SimpleNamespace(ROLE=ROLE),
            same_topology=reference,
            REPORT=REPORT,
            RESULT=WORK,
            LOCK=LOCK,
        ):
            pair.compare_same_topology(plan, control)


if __name__ == "__main__":
    main()
