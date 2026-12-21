"""Replay matched-length body fragments from different functions."""

import argparse
import fcntl
from pathlib import Path
from unittest.mock import patch

from scripts import audit_olmo31_completion_phase_donor as donor
from scripts.ifeval_run import sha, write_json


def main(offset, gpu):
    base, source, baseline = donor.freeze()
    view = "new_artifact"
    actions = source["actions"][view]
    order = sorted(actions)
    if any(a is None or len(a["forced_tokens"]) < 4 for a in actions.values()):
        raise ValueError("All matched donors must supply four tokens")
    if len({a["forced_tokens"][0] for a in actions.values()}) != 1:
        raise ValueError("The permutation must preserve initial whitespace")
    donors = {k: order[(i+offset)%len(order)] for i, k in enumerate(order)}
    changed = {k: actions[k] | {"forced_tokens": actions[v]["forced_tokens"][:4]} for k, v in donors.items()}
    dest = donor.REPORT/f"permuted_offset_{offset}"
    work = donor.WORK/dest.name
    lock = dest/"protocol.json"
    plan = {"offset": offset, "donor_ids": donors, "actions": {view: changed},
            "matched_plan_sha256": sha(donor.LOCK), "script_sha256": sha(Path(__file__)),
            "scope": "Same target prefix, whitespace token and four-token budget, with a different function "
                     "chosen by fixed cyclic ID rotation without correctness labels."}
    if lock.exists() and donor.READ(lock) != plan:
        raise ValueError("The permuted control changed")
    if not lock.exists():
        dest.mkdir(exist_ok=True)
        work.mkdir(exist_ok=True, mode=0o700)
        write_json(lock, plan)
    lease = donor.study.EVAL.fit.CORE.old.OLD.linear.WORK.parent/f"cuda{gpu}.lease"
    with lease.open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        with patch.multiple(donor, REPORT=dest, WORK=work, LOCK=lock, VIEWS={view: donor.VIEWS[view]}):
            donor.run(base, plan, baseline, gpu, (4,))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("offset", type=int, choices=(1, 7))
    cli.add_argument("--gpu", type=int, default=6)
    args = cli.parse_args()
    main(args.offset, args.gpu)
