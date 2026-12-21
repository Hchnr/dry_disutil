"""Apply the fixed common utility panel to the independently factorized global arm."""

import argparse
from unittest.mock import patch

import torch

from drydistill.olmo_independent_qk_residual import load_independent_qk_residual
from scripts import export_olmo31_global_independent_qk as independent
from scripts import score_olmo31_global_shared_utility as comparison
from scripts.ifeval_run import sha

REPORT, WORK = independent.REPORT / "common_utility", independent.WORK / "common_utility"
LOCK = REPORT / "protocol.json"


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("freeze", "run", "report"))
    cli.add_argument("--gpu", type=int, default=2)
    args = cli.parse_args()
    torch.set_num_threads(4)
    study = comparison.study
    with patch.multiple(comparison, shared=independent, REPORT=REPORT, WORK=WORK, LOCK=LOCK, __file__=__file__):
        frozen = comparison.freeze()
        if args.stage == "run":
            with patch.multiple(study, factor=independent, LOCAL=independent.ROLE, REPORT=REPORT, WORK=WORK,
                                LOCK=LOCK, load_shared_qk_residual=load_independent_qk_residual):
                study.run(frozen, independent.ROLE, study.TASKS, args.gpu)
        elif args.stage == "report":
            comparison.report(frozen)
        else:
            print(LOCK, sha(LOCK), flush=True)
