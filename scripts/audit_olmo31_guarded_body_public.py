"""Regression-check code after the sparse readout's two arithmetic anchors are protected."""

import argparse
import fcntl
from pathlib import Path
from unittest.mock import patch

from scripts import audit_olmo31_static_body_public as dense
from scripts.ifeval_run import sha, verify, write_json

REPORT = dense.REPORT.parent/"math_guard"/"code_preservation"
WORK = dense.WORK.parent/"math_guard"/REPORT.name
LOCK = REPORT/"protocol.json"
PRE_LOCK_SCRIPT_SHA = "28e45588e3aa4ab8d7777f11c24d95794eebb8f1bc2e307fe6aced40caa81b2a"


def freeze():
    base,plan,archive = dense.freeze()
    physical = REPORT.parent/"physical.json"
    receipt = dense.phase.READ(physical)
    guard = receipt["models"]["guard"]
    inputs = (Path(__file__),dense.LOCK,dense.hold.LOCK,physical,dense.REPORT/"code.json",dense.REPORT/"signature.json")
    protocol = {"pins":{str(p):sha(p) for p in inputs},"checkpoint":guard["shards"],
                "scope":"Test whether the fixed two-arithmetic-anchor readout still expresses the existing code "
                        "gains on original public prompts; this does not tune the guard or reinterpret the independent math."}
    REPORT.mkdir(exist_ok=True,parents=True)
    WORK.mkdir(exist_ok=True,mode=0o700,parents=True)
    legacy = protocol | {"pins":protocol["pins"] | {str(Path(__file__)):PRE_LOCK_SCRIPT_SHA}}
    with (REPORT/"protocol.lease").open("a") as handle:
        fcntl.flock(handle,fcntl.LOCK_EX)
        if LOCK.exists():
            if dense.phase.READ(LOCK) not in (protocol,legacy):
                raise ValueError("Code preservation protocol changed")
        else:
            write_json(LOCK,protocol)
    return base,plan,archive,guard


def same_code():
    summary, receipts = {},{}
    for part in ("code","signature"):
        current, previous = REPORT/f"{part}.json",dense.REPORT/f"{part}.json"
        new, old = (dense.phase.READ(f) for f in (current,previous))
        for record,lock in ((new,LOCK),(old,dense.LOCK)):
            verify(lock,record["protocol_sha256"])
            verify(record["raw"],record["sha256"])
        a,b = (dense.phase.READ(p["raw"]) for p in (old,new))
        receipts[str(current)] = sha(current)
        receipts[str(previous)] = sha(previous)
        for view,rows in a.items():
            base = {q["id"]:q for q in rows}
            candidate = {q["id"]:q for q in b[view]}
            if base.keys() != candidate.keys():
                raise ValueError("Preservation failed to use the original evaluation cases")
            measure = "correct" if view=="code_completion" else "strict"
            summary[view] = {"original":sum(q[measure] for q in base.values()),
                             "arithmetic_guard":sum(q[measure] for q in candidate.values()),
                             "same_tokens_finish":sum((o["tokens"],o["finish"]) ==
                                 (candidate[i]["tokens"],candidate[i]["finish"]) for i,o in base.items()),
                             "changed_passes":[i for i in base if base[i][measure]!=candidate[i][measure]]}
    write_json(REPORT/"comparison.json",{"protocol_sha256":sha(LOCK),"pins":receipts,"results":summary})
    print(summary,flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action",choices=("freeze","compare","code","signature"))
    cli.add_argument("--gpu",type=int,default=7)
    args = cli.parse_args()
    base,p,archive,guard = freeze()
    if args.action == "freeze":
        print(sha(LOCK),flush=True)
    elif args.action == "compare":
        same_code()
    else:
        lease = dense.study.EVAL.fit.CORE.old.OLD.linear.WORK.parent/f"cuda{args.gpu}.lease"
        with lease.open("a") as handle:
            fcntl.flock(handle,fcntl.LOCK_EX)
            with patch.multiple(dense,REPORT=REPORT,WORK=WORK,LOCK=LOCK),patch.object(
                dense.hold,"model_spec",lambda *_:guard
            ):
                dense.run(base,p,archive,args.gpu,args.action)
