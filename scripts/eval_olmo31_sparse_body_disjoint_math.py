"""Paired arithmetic outside every source and known public regression question."""

import argparse
import fcntl
import hashlib
from pathlib import Path

import numpy as np
import torch

from scripts import audit_olmo31_static_body_public as public
from scripts import eval_olmo31_ffn_tie_replication as source
from scripts import fit_olmo31_opening_readout as original_guard
from scripts.ifeval_run import sha, verify, write_json

REPORT = public.REPORT.parent/"disjoint_arithmetic"
WORK = public.WORK.parent/REPORT.name
LOCK, ROWS = REPORT/"protocol.json", WORK/"rows.json"
GROUPS = ("math_canonical","math_reordered")
ROLES = ("math_forward","forward","guard")
READ, SAVE = public.phase.READ, public.phase.SAVE


def freeze():
    base,old,_ = public.freeze()
    if LOCK.exists():
        p = READ(LOCK)
        for path,digest in p["pins"].items():
            verify(path,digest)
        verify(ROWS,p["rows_sha256"])
        return base,p
    used = {q["id"].split("/")[-1] for q in original_guard.freeze()["math"]}
    used.update(q["id"] for q in READ(old["math_cases"])[GROUPS[0]])
    rows = READ(source.CASES)
    eligible = sorted({q["id"] for q in rows[GROUPS[0]]} - used,
                      key=lambda i:hashlib.sha256(("olmo31-disjoint-body-math-v1/"+i).encode()).hexdigest())
    wanted = set(eligible[:48])
    if len(wanted) < 36:
        raise ValueError("Insufficient disjoint native arithmetic")
    groups = {g:[q for q in rows[g] if q["id"] in wanted] for g in GROUPS}
    if any({q["id"] for q in collection} != wanted for collection in groups.values()):
        raise ValueError("The two arithmetic views do not share exactly the same tasks")
    # Reuse the original maximum prompt padding, decode budget and B8 kernels.
    stock = public.public_math.evaluation.freeze()
    shapes = {g:stock["shape"]["official"][g] for g in GROUPS}
    for g in GROUPS:
        longest = max(len(q["input_ids"]) for q in groups[g])
        if longest > shapes[g]["prompt_width"]:
            shapes[g] = shapes[g].copy()
            width = (longest+63)//64*64
            shapes[g]["prompt_width"] = width
            shapes[g]["context"] = (width+shapes[g]["cap"]+127)//128*128
    REPORT.mkdir(exist_ok=True)
    WORK.mkdir(exist_ok=True,mode=0o700)
    SAVE(ROWS,groups)
    files = (Path(__file__),source.CASES,source.LOCK,original_guard.LOCK,public.LOCK)
    p = {"pins":{str(f):sha(f) for f in files},"rows_sha256":sha(ROWS),"shapes":shapes,
         "excluded":sorted(used),"cases":len(wanted),"noninferiority_lower_pp":-5.0,"resamples":30000,"seed":819239,
         "scope":"Official arithmetic archive outside the sparse-fit protected prompts and every public question "
                 "used to detect and repair a regression. Hash order is fixed independent of every outcome. "
                 "Natural greedy EOS and executed exact-answer grader, original two formats. "
                 "Do not select a repair on any result from this suite."}
    write_json(LOCK,p)
    return base,p


def spec(base, role):
    if role != "guard":
        return public.hold.model_spec(base,role)
    ref = READ(public.REPORT.parent/"math_guard"/"physical.json")
    return ref["models"]["guard"]


@torch.inference_mode()
def run(base,plan,role,group,gpu):
    device = torch.device(f"cuda:{gpu}")
    torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32 = False
    checkpoint = spec(base,role)
    model,tok = public.study.load(base,checkpoint,device)
    cases = READ(ROWS)[group]
    b = base["batch"]
    layout = base|{"shape":{"math_canonical":plan["shapes"][group]}}
    native = public.public_math.evaluation.native
    collected = []
    for i in range(0,len(cases),b):
        chunk = cases[i:i+b]
        if any(tok.encode(q["prompt"],add_special_tokens=False).ids != q["input_ids"] for q in chunk):
            raise ValueError("Disjoint math tokenization differs from the fixed inputs")
        batch = native.packet(model,tok,chunk,layout,"math_canonical")
        collected.extend(batch)
        print(role,group,i,len(batch),sum(q["strict"] for q in batch),flush=True)
    raw = WORK/f"{role}_{group}.json"
    SAVE(raw,collected)
    write_json(REPORT/raw.name,{"protocol_sha256":sha(LOCK),"checkpoint":checkpoint["shards"],
                               "raw":str(raw),"sha256":sha(raw),"strict":sum(q["strict"] for q in collected)})


def report(plan, roles):
    files, results = {}, {}
    for role in roles:
        results[role] = {}
        for group in GROUPS:
            p = REPORT/f"{role}_{group}.json"
            r = READ(p)
            verify(LOCK,r["protocol_sha256"])
            verify(r["raw"],r["sha256"])
            results[role][group] = {q["id"]:q["strict"] for q in READ(r["raw"])}
            files[str(p)] = sha(p)
    keys = sorted(results["math_forward"][GROUPS[0]])
    if any(set(a) != set(keys) for p in results.values() for a in p.values()):
        raise ValueError("Disjoint-math case pairing changed")
    draws = np.random.default_rng(plan["seed"]).integers(len(keys),size=(plan["resamples"],len(keys)))
    values = {role:100*np.array([[x[g][k] for k in keys] for g in GROUPS]).mean(0) for role,x in results.items()}
    stats = {}
    for role in roles:
        x = values[role]-values["math_forward"]
        interval = np.quantile(x[draws].mean(1),[.025,.975]).tolist()
        stats[role] = {"strict":{g:sum(q.values()) for g,q in results[role].items()},
                       "delta_pp":float(x.mean()),"ci95_pp":interval,
                       "passes":bool(interval[0]>=plan["noninferiority_lower_pp"])}
    out = REPORT/("comparison.json" if "guard" in roles else "unrepaired_comparison.json")
    write_json(out,{"protocol_sha256":sha(LOCK),"pins":files,"results":stats})
    print(stats,flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=("freeze","report","unrepaired",*ROLES))
    cli.add_argument("--group",choices=GROUPS,default=GROUPS[0])
    cli.add_argument("--gpu",type=int,default=0)
    args = cli.parse_args()
    base,p = freeze()
    if args.stage == "freeze":
        print(sha(LOCK),p["cases"],flush=True)
    elif args.stage in ("report","unrepaired"):
        report(p,ROLES if args.stage=="report" else ROLES[:2])
    else:
        lease = public.study.EVAL.fit.CORE.old.OLD.linear.WORK.parent/f"cuda{args.gpu}.lease"
        with lease.open("a") as handle:
            fcntl.flock(handle,fcntl.LOCK_EX)
            run(base,p,args.stage,args.group,args.gpu)
