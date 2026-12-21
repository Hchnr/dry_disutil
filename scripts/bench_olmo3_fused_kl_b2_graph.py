"""Compare native B2 graphs for the fixed fused teacher and 4.996% KL student."""

import argparse
import fcntl
from pathlib import Path
from unittest.mock import patch

import torch
from scripts import bench_olmo3_fused_kl_runtime as baseline
from scripts import bench_olmo_paired_parent_real_attention_b2_graph as b2
from scripts.ifeval_run import sha, verify, write_json


REPORT = baseline.REPORT / "packed_b2_graph"
LOCK = REPORT / "protocol.json"
OUT = REPORT / "result.json"


def freeze():
    if LOCK.exists():
        p=baseline.qk.transfer.panel.read(LOCK)
        for f,d in p["pins"].items():
            verify(Path(f),d)
        return p
    original=baseline.freeze()
    files=(Path(__file__),Path(baseline.__file__),Path(b2.__file__),baseline.LOCK,
           Path("src/drydistill/compact_olmo3_b2.py"),Path("src/drydistill/olmo3_b2_dynamic_native.py"))
    plan=original | {"pins":original["pins"] | {str(f):sha(f) for f in files},
                     "cases":{"pg19":original["case"]},"policies":list(b2.POLICIES),
                     "scope":"Same resident fused teacher and fixed KL student. Exact B2 graph choices are "
                             "tried in the pre-existing order, first exact goes to balanced twelve-pair timing. "
                             "Use the earlier frozen PG-19 requests, verify logits, cache and token witnesses, "
                             "positive data are not fitted or selected."}
    REPORT.mkdir(parents=True,exist_ok=True)
    write_json(LOCK,plan)
    return plan


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--gpu",type=int,default=2)
    opt=a.parse_args()
    p=freeze()
    print("Frozen exact B2 follow-up",sha(LOCK),flush=True)
    with (baseline.qk.transfer.panel.WORK.parent/f"cuda{opt.gpu}.lease").open("r+") as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with patch.multiple(b2, REPORT=REPORT, LOCK=LOCK, OUT=OUT, GROUPS=(baseline.ROLES,),freeze=lambda:p), \
             patch.multiple(b2.current,CANDIDATE=baseline.STUDENT,CONTRASTS=(baseline.ROLES,)):
            b2.run(torch.device(f"cuda:{opt.gpu}"))
