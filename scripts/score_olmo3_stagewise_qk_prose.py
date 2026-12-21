"""Matched prose diagnostics for the three fixed 10,240-row Q/K masks."""

import argparse
import fcntl
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from scripts import olmo3_qk_head_matched_budget as matched
from scripts import olmo3_qk_stagewise_budget as stage
from scripts import score_olmo3_qk_budget_prose as prose
from scripts.ifeval_run import sha, verify, write_json


REPORT = stage.REPORT/"prose"
LOCK = REPORT/"protocol.json"
ROLES = (*stage.ROLES,matched.ROLE)
REFERENCE = ("dense_parent","transferred_support","kl_budget")


def freeze():
    if LOCK.exists():
        plan=stage.core.panel.read(LOCK)
        for name, digest in plan["pins"].items():
            verify(Path(name),digest)
        return plan
    parent=prose.freeze()
    packages=[stage.REPORT/f"{r}.json" for r in stage.ROLES]+[matched.REPORT/f"{matched.ROLE}.json"]
    pins=(Path(__file__),Path(prose.__file__),prose.LOCK,*packages,stage.LOCK,matched.LOCK)
    plan=parent | {"pins":parent["pins"] | {str(f):sha(f) for f in pins},
                   "models":{r:parent["models"][r] for r in REFERENCE},
                   "scope":"Measure all three fixed 10,240-row masks on the same teacher-forced PG-19/C4 "
                           "diagnostics. Reuse immutable native scores from the identical previous protocol "
                           "as references. No model or data selection."}
    for r,path in zip(ROLES,packages,strict=True):
        receipt=stage.core.panel.read(path)
        verify(matched.LOCK if r==matched.ROLE else stage.LOCK,receipt["protocol_sha256"])
        plan["models"][r]=receipt
    REPORT.mkdir(parents=True,exist_ok=True)
    write_json(LOCK,plan)
    return plan


def summarize(plan):
    rng=np.random.default_rng(plan["seed"])
    result={}
    pairs=[(r,"dense_parent") for r in ROLES] + [(r,ROLES[0]) for r in ROLES[1:]]
    pairs += [(r,"kl_budget") for r in ROLES] + [(r,"transferred_support") for r in ROLES]
    for key in plan["data"]:
        observed={}
        for r in (*REFERENCE,*ROLES):
            fresh=r in ROLES
            f=(REPORT if fresh else prose.REPORT)/f"{r}_{key}.json"
            raw=stage.core.panel.read(f)
            verify(LOCK if fresh else prose.LOCK,raw["protocol_sha256"])
            observed[r]=sorted(raw["records"],key=lambda x:x["id"])
        alignment=[(r["id"],r["tokens"]) for r in observed["dense_parent"]]
        if not all([(r["id"],r["tokens"]) for r in v]==alignment for v in observed.values()):
            raise ValueError("Matched prose sources differ in IDs or target lengths")
        tokens=np.array([n for _,n in alignment])
        scores={r:np.array([x["nll"] for x in samples]) for r,samples in observed.items()}
        ids=rng.integers(0,len(tokens),size=(plan["draws"],len(tokens)))
        denom=tokens[ids].sum(1)
        contrasts={}
        for a,b in pairs:
            diff=scores[a]-scores[b]
            point=float(100*np.expm1(diff.sum()/tokens.sum()))
            ci=(100*np.expm1(np.quantile(diff[ids].sum(1)/denom,[.025,.975]))).tolist()
            contrasts[a+"_vs_"+b]={"pct":point,"ci95_pct":ci}
            print(key,a,b,point,ci,flush=True)
        result[key]={"n":len(tokens),"tokens":int(tokens.sum()),"contrasts":contrasts}
    write_json(REPORT/"paired.json",{"protocol_sha256":sha(LOCK),"domains":result})


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("role",choices=(*ROLES,"freeze","summarize"))
    cli.add_argument("--gpu",type=int,default=0)
    args=cli.parse_args()
    p=freeze()
    print("Frozen common-text depth comparison",sha(LOCK),flush=True)
    if args.role=="summarize":
        summarize(p)
    elif args.role!="freeze":
        with (stage.core.panel.WORK.parent/f"cuda{args.gpu}.lease").open("r+") as lease:
            fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
            gpu=torch.device(f"cuda:{args.gpu}")
            torch.cuda.set_device(gpu)
            with patch.multiple(prose,REPORT=REPORT,LOCK=LOCK):
                prose.score(p,args.role,gpu)
