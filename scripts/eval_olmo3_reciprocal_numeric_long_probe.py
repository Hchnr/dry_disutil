"""Compare an outcome-independent MATH subset under the archived 2048-token ceiling."""

import fcntl
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import torch

from scripts import eval_olmo3_reciprocal_numeric_holdout as bench
from scripts import report_olmo3_numeric_stability as stability
from scripts.ifeval_run import sha, verify, write_json


GPU = 3
CAP = 2048
BATCH = 12
OUT = bench.REPORT / "long_cap_probe"
WORK = bench.WORK / OUT.name
LOCK = OUT / "protocol.json"


def freeze(plan):
    salt = "drydistill/arithmetic-retention/math-cap-2048/v1"
    cases = []
    for level in range(3,6):
        rows = [q for q in plan["holdout"] if q["grade"] == f"MATH-{level}"]
        rows.sort(key=lambda q: sha256(f"{salt}/{q['id']}".encode()).digest())
        cases.extend(rows[:4])
    if len(cases)!=BATCH or len({q["id"] for q in cases})!=BATCH:
        raise ValueError("Expected four deterministic unique cases per MATH level")
    lock={"source_sha256":sha(bench.LOCK),"script_sha256":sha(Path(__file__)),"gpu":GPU,"cap":CAP,"batch":BATCH,
          "selection":salt,"ids":[q["id"] for q in cases],"reference_cap":plan["cap"],
          "scope":"Same prompt and native BF16 SDPA. The 768-token completion floor motivated this cap diagnostic. "
                  "Choose four MATH IDs independently of outcomes from each previously frozen level, then compare "
                  "the same two immutable physical checkpoints at the archived long ceiling from fresh KV caches."}
    OUT.mkdir(parents=True,exist_ok=True)
    WORK.mkdir(parents=True,exist_ok=True,mode=0o700)
    if LOCK.exists():
        if bench.read(LOCK)!=lock:
            raise ValueError("Long cap probe registration changed")
    else:
        write_json(LOCK,lock)
    return cases


def main():
    plan=bench.freeze()
    cases=freeze(plan)
    wanted={q["id"] for q in cases}
    previous={r:{x["id"]:x for gpu in (3,4) for x in (
        bench.checked(plan,r,"holdout",gpu) if bench.raw_path(r,"holdout",gpu).exists()
        else stability.replica(plan)[r]) if x["id"] in wanted} for r in ("baseline","joint")}
    with (bench.WORK.parents[3]/"cuda3.lease").open("r+") as lease:
        fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
        torch.cuda.set_device(GPU)
        torch.set_float32_matmul_precision("highest")
        with patch.multiple(bench, LOCK=LOCK, WORK=WORK, CAP=CAP, BATCH=BATCH, cases_on=lambda *_:cases):
            for role in ("baseline","joint"):
                bench.evaluate(plan,role,"holdout",GPU)
            extended={role:bench.checked(plan,role,"holdout",GPU) for role in ("baseline","joint")}
            receipt={role:sha(bench.raw_path(role,"holdout",GPU)) for role in extended}
    for r in previous:
        if previous[r].keys()!=wanted:
            raise ValueError("The matched short cap cohort was not available")
    summary={"protocol_sha256":sha(LOCK),"raw_sha256":receipt,
             "previous_768":{r:{key:sum(bool(x[key]) for x in old.values()) for key in ("strict","correct","terminal")}
                             for r,old in previous.items()},
             "paired_2048":stability.contrast(extended["baseline"],extended["joint"],
                                               set(plan["models"]["joint"]["changed_readout_rows"])),
             "parsed_2048":{r:sum(x["correct"] for x in rows) for r,rows in extended.items()}}
    write_json(OUT/"paired.json",summary)
    print(summary,flush=True)


if __name__ == "__main__":
    main()
