"""Use the shortest equal-dose authentic windows containing the target scope words."""

import argparse
import fcntl
from pathlib import Path
from unittest.mock import patch

import torch

from scripts import audit_olmo31_native_recheck_window as window
from scripts.ifeval_run import sha, write_json

REPORT = window.REPORT.with_name("scope_window")
WORK = window.WORK.with_name("scope_window")
LOCK, BOOK = REPORT / "protocol.json", WORK / "cases.json"
WIDTH = 8


def freeze():
    already_frozen = LOCK.exists()
    p, note = window.freeze()
    if already_frozen:
        return p,note
    keep={k:v for k,v in note["pairs"].items() if k.endswith("/turn")}
    chosen=window.READ(BOOK)
    selected={k:chosen[k] for pair in keep.values() for k in pair.values()}
    window.PRIVATE(BOOK,selected)
    note["pairs"]=keep
    note["book_sha256"]=sha(BOOK)
    note["pins"][str(Path(__file__))]=sha(Path(__file__))
    note["pins"][str(window.base.REPORT/"bounded_window"/"result.json")]=sha(
        window.base.REPORT/"bounded_window"/"result.json")
    note["scope"]=("Exploratory archive-only follow-up after the one- and four-token start windows did "
                   "not correct the requested amount. Fix the two original turn positions and equal "
                   "eight-token authentic donor and paired other-request windows. Eight is the shortest "
                   "common observed length to include both the first explicit assigned/total focus words; "
                   "no answer, other number, operation result or EOS is supplied. Use exact Math "
                   "self replay and counterpart controls. No selection or hidden confirmation is claimed.")
    write_json(LOCK,note)
    return p,note


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode",choices=("freeze","run"))
    args=cli.parse_args()
    with patch.multiple(window,REPORT=REPORT,WORK=WORK,LOCK=LOCK,BOOK=BOOK,WIDTH=WIDTH):
        plan, lock=freeze()
        if args.mode=="run":
            lease=window.base.prior.row_study.base.shared.state.ladder.PAIR.OLD.linear.WORK.parent/"cuda0.lease"
            with lease.open("a") as holder:
                fcntl.flock(holder,fcntl.LOCK_EX)
                torch.cuda.set_device(0)
                torch.backends.cuda.matmul.allow_tf32=False
                window.run(plan,lock,0)
