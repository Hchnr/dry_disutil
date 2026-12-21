"""Check common-base utility on the frozen native sparse body checkpoint."""

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np

from scripts import eval_olmo31_static_body_holdout as hold
from scripts import fit_olmo31_sparse_body_transport as sparse
from scripts import score_olmo31_math_row_transplant_utility as common
from scripts.ifeval_run import sha, verify, write_json

REPORT = sparse.REPORT/"original_utility"
WORK = sparse.WORK/"original_utility"
LOCK = REPORT/"protocol.json"
ROLE = "body_static_forward"


def freeze():
    original = common.freeze()
    base,_ = hold.freeze()
    spec = hold.model_spec(base,"forward")
    path = Path(spec["path"])
    old_tokenizer = original["frozen_files"][common.ROLE]["tokenizer.json"]["sha256"]
    if sha(path/"tokenizer.json") != old_tokenizer:
        raise ValueError("The common-base tokenizer changed")
    fingerprints = spec["shards"] | {name:sha(path/name) for name in ("config.json","tokenizer.json")}
    refs = (Path(__file__),common.LOCK,sparse.LOCK,sparse.RESULT,sparse.REPORT/"physical_checkpoints.json")
    plan = {k:original[k] for k in ("datasets","scorer","settings","gate","reference_outputs")}
    plan |= {"count":base["parameters"],"model_paths":{ROLE:spec["path"]},
             "frozen_files":{ROLE:{k:{"path":str(path/k),"sha256":v} for k,v in fingerprints.items()}},
             "pins":{str(f):sha(f) for f in refs}}
    if LOCK.exists():
        if hold.phase.READ(LOCK) != plan:
            raise ValueError("The common-base utility inputs changed")
    else:
        for key,digest in fingerprints.items():
            verify(path/key,digest)
        REPORT.mkdir(exist_ok=True,parents=True)
        write_json(LOCK,plan)
    return plan,original


def compare(plan, original, reference):
    summary = {}
    for task in common.TASKS:
        a, x = common.gate.checked_runs(plan,WORK,ROLE,task)
        b, y = common.gate.checked_runs(original,reference,"math_forward",task)
        if a["protocol"] != b["protocol"] or [(q["id"],q["label"]) for q in x] != [(q["id"],q["label"]) for q in y]:
            raise ValueError("The candidate did not evaluate the same inputs and labels")
        old,new = (np.array([int(q["correct"]) for q in r]) for r in (y,x))
        summary[task] = {"questions":len(x),"delta_pp":100*float((new-old).mean()),
                         "selected_option_changes":sum(q["pred"]!=r["pred"] for q,r in zip(x,y,strict=True))}
    write_json(REPORT/"dense_comparison.json",{"protocol_sha256":sha(LOCK),"tasks":summary})
    print(summary,flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("command",choices=("run","report","freeze"))
    cli.add_argument("--device",default="cuda:1")
    cli.add_argument("--tasks",nargs="+",choices=common.TASKS,default=common.TASKS)
    args = cli.parse_args()
    plan,original = freeze()
    reference = common.result_path(original)
    with patch.multiple(common,ROLE=ROLE,REPORT=REPORT,LOCK=LOCK,result_path=lambda _:WORK):
        if args.command == "run":
            common.run(plan,args.tasks,args.device)
        elif args.command == "report":
            common.report(plan)
        else:
            print(sha(LOCK),flush=True)
    if args.command == "report":
        compare(plan,original,reference)
