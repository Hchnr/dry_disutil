"""Re-evaluate capped free-program trajectories at a longer unchanged horizon."""

import argparse
from pathlib import Path

import torch

from scripts import eval_olmo31_ordering_without_prefix as natural
from scripts.ifeval_run import sha,write_json


study,transport = natural.study,natural.transport
LOCK = study.REPORT/"long_natural_protocol.json"


def freeze(plan):
    original, records = natural.freeze(plan)
    if LOCK.exists():
        return study.leases.pinned(LOCK), records
    pilot = study.REPORT/"paired_column_natural_holdout.json"
    trial = study.leases.pinned(pilot)
    if not all(q["finish"]=="length" and len(q["tokens"])==original["cap"] for q in trial["rows"]):
        raise ValueError("The longer score is a censoring diagnosis for the measured full-cap pilot")
    paths = (Path(__file__),natural.LOCK,pilot)
    lock = {"pins":{str(p):sha(p) for p in paths},"old_cap":original["cap"],"cap":768,
            "batch":original["batch"],"roles":list(transport.ARMS),
            "scope":"Post-pilot censoring check. No selection or further fitting. Exact original prompts, "
                    "all five physically locked arms, actual EOS, and a prefix check against any 256-token record."}
    write_json(LOCK,lock)
    return lock,records


def compare_prefix(role,rows,horizon):
    earlier = study.REPORT/f"{role}_natural_holdout.json"
    if not earlier.exists():
        return None
    old = study.leases.pinned(earlier)
    same = {}
    for a,b in zip(old["rows"],rows,strict=True):
        if a["id"]!=b["id"]:
            raise ValueError("Changed the original program order")
        if a["finish"]=="eos":
            unchanged = a["tokens"]==b["tokens"] and b["finish"]=="eos"
        else:
            unchanged = len(a["tokens"])==horizon and b["tokens"][:horizon]==a["tokens"]
        same[a["id"]] = unchanged
    return {"sha256":sha(earlier),"matches":sum(same.values()),"total":len(rows),"same":same}


def run(role,gpu):
    plan,_ = transport.frozen_candidate()
    lock,records = freeze(plan)
    with study.leases.gpu_lease(gpu) as device:
        torch.use_deterministic_algorithms(True)
        torch.set_float32_matmul_precision("highest")
        model,tok = study.open_role(plan,role,device)
        rows = study.original.generate(model,tok,records,plan | {"batch":lock["batch"],"cap":lock["cap"]})
        prefix = compare_prefix(role,rows,lock["old_cap"])
        counts = {k:sum(r[k] for r in rows) for k in ("strict","correct")}
        counts["eos"] = sum(r["finish"]=="eos" for r in rows)
        modes = {m:sum(r["strict"] for q,r in zip(records,rows,strict=True) if q["mode"]==m)
                 for m in study.fixture.DESCRIPTIONS}
        write_json(study.REPORT/f"{role}_long_natural.json",
                   {"pins":{str(LOCK):sha(LOCK)},"role":role,"gpu":gpu,
                    "counts":counts,"modes":modes,"short_prefix":prefix,"rows":rows})
        print(role,"long natural",counts,modes,
              None if prefix is None else f"{prefix['matches']}/{prefix['total']}",flush=True)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("role",choices=("freeze",*transport.ARMS))
    cli.add_argument("--gpu",type=int,default=0)
    args = cli.parse_args()
    if args.role=="freeze":
        plan,_=transport.frozen_candidate()
        print(freeze(plan)[0],flush=True)
    else:
        run(args.role,args.gpu)
