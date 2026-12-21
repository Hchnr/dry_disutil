"""Score the frozen globally allocated shared factor on the original public code panel."""

import argparse
from unittest.mock import patch

from scripts import eval_olmo31_shared_qk_public as prior
from scripts import export_olmo31_global_shared_qk as shared
from scripts.ifeval_run import sha

REPORT = shared.REPORT / "public_humaneval"
WORK = shared.WORK / "public_humaneval"
LOCK = REPORT / "protocol.json"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "run", "compare"))
    parser.add_argument("--gpu", type=int, default=1)
    args = parser.parse_args()
    primary = prior.base.freeze()
    with patch.multiple(prior, candidate=shared, ROLE=shared.ROLE, REPORT=REPORT, WORK=WORK, LOCK=LOCK):
        plan = prior.freeze(primary)
    if args.stage == "run":
        with patch.multiple(prior.base, LOCK=LOCK, WORK=WORK, REPORT=REPORT,
                            load_variable=prior.load_shared_qk_residual):
            prior.base.run(plan, (shared.ROLE,), args.gpu)
    elif args.stage == "compare":
        with patch.multiple(prior.reuse, REPORT=REPORT, WORK=WORK, LOCK=LOCK, ROLE=shared.ROLE):
            prior.reuse.compare(primary, plan)
    else:
        print(LOCK, sha(LOCK), flush=True)
