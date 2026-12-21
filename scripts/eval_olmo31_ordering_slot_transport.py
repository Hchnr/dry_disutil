"""Verify cold source protection before scoring the frozen independent pairs."""

import argparse
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from scripts import compile_olmo31_ordering_slot as compiled
from scripts import expand_olmo31_ordering_slot_span as expanded
from scripts.ifeval_run import sha, write_json


study,evidence = compiled.study,compiled.evidence
CHECK = study.REPORT/"cold_source.json"
LOCK = study.REPORT/"paired_holdout_protocol.json"
RESULT = study.REPORT/"paired_holdout_scores.json"
CANDIDATE = expanded.PROOF
ARMS = (*compiled.DEST,*study.ROLES)


def frozen_candidate():
    entries = study.leases.pinned(CANDIDATE)
    if not entries["passed"]:
        raise ValueError("No qualified physical outputs were sealed")
    return study.freeze() | {"models":study.freeze()["models"] | entries["models"]},entries


def compare_source(plan,compiled_case,gpu):
    if CHECK.exists():
        return study.leases.pinned(CHECK)
    cases = study.cases(plan,"source")
    pins = {str(p):sha(p) for p in (Path(__file__),CANDIDATE,study.LOCK)}
    anchors = set(compiled_case["confirmations"])
    old = {}
    for shape in plan["shapes"]:
        receipt,old[shape] = evidence.archive("fixed_masked",shape)
        pins[str(receipt)] = sha(receipt)
    scores = {}
    with study.leases.gpu_lease(gpu) as device:
        torch.use_deterministic_algorithms(True)
        torch.set_float32_matmul_precision("highest")
        for role in compiled.DEST:
            model,tok = study.open_role(plan,role,device)
            success, protect = set(anchors),True
            by_shape = {}
            for shape in plan["shapes"]:
                rows,_ = study.generate(model,tok,cases,plan,shape)
                by_shape[str(shape)] = rows
                for q in rows:
                    before = old[shape][q["id"]]
                    if q["mode"]=="visit":
                        protect &= q["tokens"][0]==before["tokens"][0] and (not before["strict"] or q["strict"])
                    elif q["id"] in success and not (q["tokens"][0]==compiled_case["token"] and q["strict"]):
                        success.remove(q["id"])
                print(role,"cold source",shape,counts(rows),flush=True)
            scores[role] = {"rows":by_shape,"strict_both_adapted":sorted(success),"visit_protected":protect}
            del model
            torch.cuda.empty_cache()
    main = scores[compiled.DEST[0]]
    checked = {"pins":pins,"gpu":gpu,"results":scores,
               "passed":main["visit_protected"] and len(main["strict_both_adapted"])>=2}
    write_json(CHECK,checked)
    return checked


def counts(rows):
    return {mode:sum(q["strict"] and q["mode"]==mode for q in rows) for mode in study.fixture.DESCRIPTIONS}


def paired(plan):
    if LOCK.exists():
        return study.leases.pinned(LOCK)
    if not study.leases.pinned(CHECK)["passed"]:
        raise ValueError("Independent cases are sealed until the cold source preservation check passes")
    files = (Path(__file__),study.LOCK,CANDIDATE,CHECK)
    lock = {"pins":{str(p):sha(p) for p in files},"weights":plan["models"],
            "cases_sha256":plan["suites"]["holdout"]["sha256"],"roles":list(ARMS),"bootstrap_draws":20000,
            "seed":913413,"strict":"All assertions and actual EOS at both B1 and B4. Pairs of opposite tasks "
                                     "within the same function are bootstrapped as one independent cluster."}
    write_json(LOCK,lock)
    return lock


def run(plan,roles,gpu):
    frozen = paired(plan)
    if roles == ARMS:
        roles = frozen["roles"]
    cases = study.cases(plan,"holdout")
    with study.leases.gpu_lease(gpu) as device:
        torch.use_deterministic_algorithms(True)
        torch.set_float32_matmul_precision("highest")
        for role in roles:
            receipt = study.REPORT/f"{role}_holdout.json"
            if receipt.exists():
                study.leases.pinned(receipt)
                continue
            net,tok = study.open_role(plan,role,device)
            by_shape = {}
            started = monotonic()
            for shape in plan["shapes"]:
                rows,_ = study.generate(net,tok,cases,plan,shape)
                by_shape[str(shape)] = rows
                print(role,"held scores",shape,counts(rows),flush=True)
            write_json(receipt,{"pins":{str(LOCK):sha(LOCK)},"role":role,"gpu":gpu,
                                "seconds":monotonic()-started,"records":by_shape})
            del net
            torch.cuda.empty_cache()


def summarize(plan):
    lock = paired(plan)
    cases = study.cases(plan,"holdout")
    family_names = sorted({q["family"] for q in cases})
    receipt_paths = [study.REPORT/f"{role}_holdout.json" for role in ARMS]
    results = {}
    for role,filename in zip(ARMS,receipt_paths,strict=True):
        data = study.leases.pinned(filename)
        one,four = [data["records"][str(s)] for s in (1,4)]
        if [r["id"] for r in one] != [q["id"] for q in cases] or [r["id"] for r in four]!=[q["id"] for q in cases]:
            raise ValueError("A paired response no longer matches its test case")
        shared = [a["strict"] and b["strict"] for a,b in zip(one,four,strict=True)]
        row = np.array([[passed for q,passed in zip(cases,shared,strict=True) if q["family"]==name]
                        for name in family_names]).mean(1)
        results[role] = {"counts":{str(s):counts(data["records"][str(s)]) for s in (1,4)},
                         "both":{m:sum(p and q["mode"]==m for p,q in zip(shared,cases,strict=True))
                                 for m in study.fixture.DESCRIPTIONS},"clusters":row.tolist()}
    sampled = np.random.default_rng(lock["seed"]).integers(len(family_names),size=(lock["bootstrap_draws"],len(family_names)))
    matrix = {role:np.array(result["clusters"]) for role,result in results.items()}
    summary = {}
    target = matrix[compiled.DEST[0]]
    for role in (*compiled.DEST[1:],study.ROLES[0],"best_teacher"):
        other = matrix[role] if role!="best_teacher" else None
        d = target[sampled].mean(1)
        q = other[sampled].mean(1) if other is not None else np.maximum(
            *[matrix[teacher][sampled].mean(1) for teacher in study.ROLES[1:]])
        base = other.mean() if other is not None else max(matrix[t].mean() for t in study.ROLES[1:])
        summary[role] = {"delta_points":float(100*(target.mean()-base)),
                         "ci95_points":(100*np.quantile(d-q,[.025,.975])).tolist()}
    result = {"pins":{str(f):sha(f) for f in (LOCK,*receipt_paths)},"results":results,"paired":summary}
    write_json(RESULT,result)
    print(results,summary,flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=("source","holdout","summarize"))
    cli.add_argument("--arm",choices=ARMS,nargs="+")
    cli.add_argument("--gpu",type=int,default=7)
    args = cli.parse_args()
    plan,record = frozen_candidate()
    if args.stage=="source":
        print(compare_source(plan,record,args.gpu)["passed"],flush=True)
    elif args.stage=="holdout":
        run(plan,tuple(args.arm) if args.arm else ARMS,args.gpu)
    else:
        summarize(plan)
