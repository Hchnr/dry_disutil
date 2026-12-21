"""Replay the exact previous 40 actual targets against both small hybrid heads."""

import argparse
from collections import Counter
from contextlib import ExitStack
import fcntl
from pathlib import Path
from statistics import fmean
from unittest.mock import patch

import audit_olmo32b_witness_copy_targets as original
import olmo32b_rare_output_hybrid_basis as trial
import torch

from drydistill.eval_data import read_jsonl

REPORT=trial.REPORT/"same_real_targets"
first,witness,anchors=trial.first,trial.witnesses,trial.anchors
base,shared=trial.base,trial.shared


def key(row):
    return row["id"],row["token_id"],row["causal_prefix_tokens"],row["prior_distance"]


def freeze(devices):
    wider=trial.common.REPORT/"same_real_targets"
    previous=original.REPORT
    earlier={task:list(read_jsonl(previous/f"{task}.jsonl")) for task in shared.TASKS}
    larger={task:list(read_jsonl(wider/f"{task}.jsonl")) for task in shared.TASKS}
    files=[Path(__file__),Path(original.__file__),Path(trial.__file__),trial.REPORT/"construction.json",
           trial.REPORT/"protocol.json",trial.REPORT/"matched_hybrids.json"]
    for task, rows in earlier.items():
        if Counter(map(key,rows))!=Counter(map(key,larger[task])):
            raise ValueError("The original and wider diagnostic did not score the same positions")
        files.extend((previous/f"{task}.jsonl",wider/f"{task}.jsonl"))
    if sum(map(len,earlier.values()))!=40:
        raise ValueError("No substitute for the original exact 40 true targets")
    files.extend(trial.OUT/role/first.accepted.MANIFEST for role in trial.ROLES)
    contract={"source_sha256":{str(p):shared.sha256(p) for p in files},
              "devices":[str(d) for d in devices],
              "keys":{task:[list(key(x)) for x in rows] for task,rows in earlier.items()},
              "scope":"Already observed 40 positions. Same complete BF16 native hidden state across four fitted "
                      "heads. No tuning, ranking or replacement of target positions. Larger near-equal two "
                      "basis heads linked as descriptive capacity references."}
    lock=REPORT/"predeclared_keys.json"
    if lock.exists() and base.read(lock)!=contract:
        raise ValueError("The already fixed real-target diagnosis was changed")
    if not lock.exists():
        shared.save(lock,contract)
    return contract,earlier,larger


def summarize_all(known,larger,plan):
    results={}
    mapped_heads={"larger_spectral":"spectral_partition","larger_global":"global_rank1732"}
    for task,d in known.items():
        out=REPORT/f"{task}.jsonl"
        rows=list(read_jsonl(out))
        p=Counter(tuple(x) for x in plan["keys"][task])
        if Counter(map(key,rows))!=p:
            raise ValueError("Did not replay the complete previous 40-key multiset")
        previous={key(x):x for x in d}
        wider={key(x):x for x in larger[task]}
        for row in rows:
            old=previous[key(row)]["heads"]
            if any(row["heads"][name]!=old[name] for name in ("complete_output","prior")):
                raise ValueError("The fixed old control head changed")
            other=wider[key(row)]["heads"]
            for label,name in mapped_heads.items():
                row["heads"][label]=other[name]
        domains={}
        for group,in_window in (("previously_in_window",True),("first_in_window",False)):
            selected=[x for x in rows if (x["prior_distance"] is not None)==in_window]
            diff=[x["heads"][trial.ROLES[0]]["target_nll"]-x["heads"][trial.ROLES[1]]["target_nll"]
                  for x in selected]
            c=Counter(x["id"] for x in selected)
            domains[group]={"targets":len(selected),"documents":len(c),"largest_document_targets":max(c.values()),
                            "spectral_minus_random_hybrid_NLL":fmean(diff),
                            "positions_spectral_NLL_lower":sum(x<0 for x in diff),
                            "positions_spectral_NLL_higher":sum(x>0 for x in diff),
                            "positions_equal":sum(x==0 for x in diff)}
        results[task]={"observed_raw_sha256":shared.sha256(out),"means_with_fixed_wider_control":original.summarize(rows),
                       "paired_hybrid":domains}
    path=REPORT/"comparison_to_larger_and_prior.json"
    shared.save(path,{"predeclared_keys_sha256":shared.sha256(REPORT/"predeclared_keys.json"),
                      "full_old_prior_exact_each_position":True,"all_40_keys_paired":True,"tasks":results})
    print(results,flush=True)


def run(devices):
    locked, known, larger=freeze(devices)
    stored=witness.stored_head

    def head(folder,device):
        if Path(folder).parent==trial.OUT:
            with patch.object(anchors,"AnchoredReadout",trial.HybridReadout):
                return stored(folder,device)
        return stored(folder,device)

    with patch.object(original,"REPORT",REPORT), patch.multiple(witness,OUT=trial.OUT,ROLES=trial.ROLES,stored_head=head):
        original.run(devices)
    summarize_all(known,larger,locked)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--devices",nargs=2,type=int,default=(1,3))
    args=p.parse_args()
    if len(set(args.devices))!=2:
        p.error("Use two distinct devices")
    REPORT.mkdir(exist_ok=True)
    with ExitStack() as locks:
        for i in sorted(args.devices):
            lease=locks.enter_context((base.ROOT.parent/f"cuda{i}.lease").open("r+"))
            fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
        torch.cuda.set_device(args.devices[0])
        torch.set_float32_matmul_precision("highest")
        run([torch.device(f"cuda:{i}") for i in args.devices])


if __name__=="__main__":
    main()
