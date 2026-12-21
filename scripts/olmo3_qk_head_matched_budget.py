"""Match per-head Q/K budgets and test exact incremental KL selection."""

import argparse
from collections import Counter
import fcntl
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from scripts import olmo3_qk_stagewise_budget as stage
from scripts.ifeval_run import sha, verify, write_json


source, core = stage.original,stage.core
REPORT = stage.REPORT.with_name("physical_compression_transfer_head_matched_qk")
WORK = stage.WORK.with_name(REPORT.name)
LOCK = REPORT / "protocol.json"
ROLE = "head_matched_exact"
REFERENCES = stage.REPORT/"masks_frozen_before_check.json"


def freeze():
    if LOCK.exists():
        plan=core.panel.read(LOCK)
        for name,digest in plan["pins"].items():
            verify(Path(name),digest)
        return plan
    original=stage.freeze()
    verify(stage.LOCK,core.panel.read(REFERENCES)["protocol_sha256"])
    paths=(Path(__file__),Path(stage.__file__),Path(source.__file__),stage.LOCK,REFERENCES)
    plan=original | {"pins":{str(p):sha(p) for p in paths},
        "scope":"Follow-up after observing the prior breadth constraint. Keep the nested control's exact "
                "fully missing plane count in every head. At each head select one additional full plane, "
                "reranking the top six first-order neighbors using exact attention KL in the updated logits. "
                "Math and code share the old robust two-domain selector. Use the original six historical fit "
                "traces, the same two check traces, no weight optimization or reserved inputs. Compare against "
                "the already exported equal-budget nested control and the first stagewise arm."}
    WORK.mkdir(parents=True,exist_ok=True)
    REPORT.mkdir(parents=True,exist_ok=True)
    write_json(LOCK,plan)
    return plan


def slice_heads(s, active):
    return stage.Replay(tuple(a[active] for a in s.exact),tuple(a[active] for a in s.inherited),
                        s.probability[active],s.logits[active],s.scaling)


def mean_by_domain(a, cases):
    return torch.stack([torch.stack([m for m,r in zip(a,cases,strict=True) if r["domain"]==d]).mean(0)
                        for d in core.DOMAINS]).cpu().numpy()


@torch.inference_mode()
def select(model, plan, payload, inherited):
    choices=core.panel.read(REFERENCES)["roles"]["nested_kl_10240"]
    if any(r["rows"] != 4 for r in choices):
        raise ValueError("A non-complete plane in the registered head budget")
    quotas = Counter((r["layer"],r["head"]) for r in choices)
    heads=model.config.num_attention_heads
    eligible=stage.group_cost(inherited,heads)==4
    fit=[r for r in plan["histories"] if r["role"]=="fit"]
    check=[r for r in plan["histories"] if r["role"]=="check"]
    states=[]
    for row in fit:
        states.append(stage.capture(model,row,payload,inherited))
        print("head-matched native capture",row["id"],flush=True)
    selected=[]
    for i,layer in enumerate(zip(*states,strict=True)):
        limits=np.array([quotas[i,h] for h in range(heads)])
        for step in range(limits.max()):
            live=np.flatnonzero(limits>step)
            subset=[slice_heads(r,live) for r in layer]
            initial=stage.robust(mean_by_domain([stage.first_order(r) for r in subset],fit))
            within=eligible[i,live]
            if not within.any(1).all():
                raise ValueError("A head has no remaining allowed complete planes")
            shortlist=np.argsort(-np.where(within,initial,-np.inf),axis=1,kind="stable")[:,:plan["shortlist_per_head"]]
            ids=torch.tensor(shortlist,device=subset[0].logits.device)
            exact=mean_by_domain([stage.exact_gains(r,ids) for r in subset],fit)
            benefit=stage.robust(exact)
            rank=np.argmax(np.where(np.take_along_axis(within,shortlist,axis=1),benefit,-np.inf),axis=1)
            atoms=[{"layer":i,"head":int(h),"plane":int(shortlist[j,k]),"rows":4,
                    "exact_domain_gain":exact[:,j,k].tolist()} for j,(h,k) in enumerate(zip(live,rank,strict=True))]
            for a in atoms:
                eligible[i,a["head"],a["plane"]]=False
            selected.extend(atoms)
            stage.replay_update(layer,atoms,heads)
        if i%8==7:
            print("chosen layers through",i,len(selected),flush=True)
    if Counter((r["layer"],r["head"]) for r in selected)!=quotas:
        raise ValueError("A physical head quota differs from the control")
    write_json(REPORT/"masks_frozen_before_check.json",{"protocol_sha256":sha(LOCK),"roles":{ROLE:selected}})
    alternatives={ROLE:source.restored_masks(inherited,selected,heads)}
    probes=alternatives | {"nested_control":source.restored_masks(inherited,choices,heads)}
    del states, layer, subset
    summary={r["id"]:{"domain":r["domain"],"metrics":source.replay(model,r,payload,inherited,probes)} for r in check}
    write_json(REPORT/"probe_check.json",{"protocol_sha256":sha(LOCK),"histories":summary})
    return alternatives,sum(len(r["input_ids"]) for r in plan["histories"])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("operation",choices=("build","evaluate"))
    p.add_argument("--gpu",type=int,default=3)
    args=p.parse_args()
    plan=freeze()
    print("Frozen identical Q/K head budget",sha(LOCK),flush=True)
    with (core.panel.WORK.parent/f"cuda{args.gpu}.lease").open("r+") as lease:
        fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
        dev=torch.device(f"cuda:{args.gpu}")
        torch.cuda.set_device(dev)
        torch.set_float32_matmul_precision("highest")
        if args.operation=="build":
            with patch.multiple(source,REPORT=REPORT,WORK=WORK,LOCK=LOCK,ROLES=(ROLE,),frozen_scores=select):
                source.build(plan,dev)
        else:
            with patch.multiple(core,REPORT=REPORT,WORK=WORK,LOCK=LOCK):
                core.evaluate(plan,ROLE,dev)
