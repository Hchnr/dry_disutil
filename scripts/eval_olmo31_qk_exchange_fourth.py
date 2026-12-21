"""Fixed Fourth replay for the prespecified primary action exchange."""

import argparse
import fcntl
from unittest.mock import patch

from scripts import eval_olmo31_body_head_factorial as factorial
from scripts import eval_olmo31_compact_arithmetic_holdout as bank
from scripts import eval_olmo31_native_math_holdout as native
from scripts import eval_olmo31_tail5098_qk_three_arms as comparisons
from scripts.ifeval_run import sha, verify

REPORT, WORK = comparisons.REPORT / "fourth_followup", comparisons.WORK / "fourth_followup"
LOCK, ROLE = REPORT / "protocol.json", "repair_5098"


def freeze():
    original = bank.freeze()
    receipt = comparisons.REPORT / f"{ROLE}.json"
    record = native.read(receipt)
    verify(comparisons.LOCK, record["protocol_sha256"])
    verify(record["source_receipt"], record["source_receipt_sha256"])
    plan = original | {"models": original["models"] | {ROLE: record["model"]},
                       "action_enrollment_sha256": sha(receipt), "matched_original_sha256": sha(bank.LOCK)}
    REPORT.mkdir(exist_ok=True, parents=True)
    WORK.mkdir(exist_ok=True, parents=True, mode=0o700)
    factorial.write_once(LOCK, plan)
    return plan


def run(plan, group, gpu):
    lease = native.native.official.linear.WORK.parent / f"cuda{gpu}.lease"
    with lease.open("a") as card, patch.multiple(native, REPORT=REPORT, WORK=WORK, LOCK=LOCK, ROWS=bank.ROWS):
        fcntl.flock(card, fcntl.LOCK_EX)
        native.run(plan, ROLE, group, gpu)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("group", choices=native.GROUPS)
    cli.add_argument("--gpu", required=True, type=int)
    args = cli.parse_args()
    run(freeze(), args.group, args.gpu)
