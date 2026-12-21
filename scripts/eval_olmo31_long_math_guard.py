"""Cold-evaluate guarded weights on code and previously frozen disjoint arithmetic."""

import argparse
import fcntl
from pathlib import Path
from unittest.mock import patch

import numpy as np

from scripts import fit_olmo31_long_math_guard as fit
from scripts.ifeval_run import sha, verify, write_json

study, disjoint, public = fit.parent.study, fit.track.disjoint, fit.public
REPORT, WORK = fit.REPORT/"evaluation", fit.WORK/"evaluation"
LOCK = REPORT/"protocol.json"
PRE_ROUTING_SCRIPT_SHA = "c3884e1fbf36ee7eb9d46a5a015fb1fb668baf99973e930a3ff147f8ebc59f51"


def freeze():
    base, _, _ = fit.freeze()
    _, arithmetic = disjoint.freeze()
    _, benchmark, archive = public.freeze()
    f = (Path(__file__),fit.LOCK,fit.track.LOCK,disjoint.LOCK,disjoint.ROWS,public.LOCK)
    p = {"pins":{str(a):sha(a) for a in f},
         "scope":"Cold native BF16 of the finished protected rows; reuse the frozen disjoint arithmetic and "
                 "the original full program and signature outputs. Compare with the seed and original parent. "
                 "The disjoint archive had previously been scored under other methods, so new author arithmetic "
                 "is the independent qualification rather than this replication."}
    REPORT.mkdir(exist_ok=True,parents=True)
    WORK.mkdir(exist_ok=True,parents=True,mode=0o700)
    with (REPORT/"plan.lease").open("a") as handle:
        fcntl.flock(handle,fcntl.LOCK_EX)
        legacy = p | {"pins": p["pins"] | {str(Path(__file__)):PRE_ROUTING_SCRIPT_SHA}}
        if LOCK.exists() and fit.READ(LOCK) not in (p,legacy):
            raise ValueError("Long-trajectory comparison dependencies changed")
        if not LOCK.exists():
            write_json(LOCK,p)
    return base,arithmetic,benchmark,archive


def candidate(role):
    receipt = fit.READ(fit.MODELS)
    verify(fit.LOCK,receipt["protocol_sha256"])
    verify(fit.BUILD,receipt["construction_sha256"])
    return receipt["models"][role]


def collect(path, lock, hash_key):
    r = fit.READ(path)
    verify(lock,r["protocol_sha256"])
    verify(r["raw"],r[hash_key])
    return fit.READ(r["raw"])


def summarize_math(roles):
    group_map = {"old":{g:(disjoint.REPORT/f"math_forward_{g}.json",disjoint.LOCK) for g in disjoint.GROUPS},
                 "seed":{g:(disjoint.REPORT/f"guard_{g}.json",disjoint.LOCK) for g in disjoint.GROUPS}}
    for role in roles:
        group_map[role] = {g:(REPORT/role/f"{role}_{g}.json",LOCK) for g in disjoint.GROUPS}
    book = {role:{g:{q["id"]:q for q in collect(p,lock,"sha256")} for g,(p,lock) in samples.items()}
            for role,samples in group_map.items()}
    ids = sorted(book["old"][disjoint.GROUPS[0]])
    if any(set(p)!=set(ids) for families in book.values() for p in families.values()):
        raise ValueError("Disjoint arithmetic outcomes cannot be paired")
    d = np.random.default_rng(21172).integers(len(ids),size=(30000,len(ids)))
    score = {role:100*np.array([[items[g][k]["strict"] for k in ids] for g in disjoint.GROUPS]).mean(0)
             for role,items in book.items()}
    observed = {}
    for ref in book:
        values = score["long_guard"]-score[ref]
        observed[ref] = {"strict_by_style":{g:sum(q["strict"] for q in book[ref][g].values())
                                            for g in disjoint.GROUPS},"difference_pp":float(values.mean()),
                         "ci95_pp":np.quantile(values[d].mean(1),[.025,.975]).tolist()}
    write_json(REPORT/"arithmetic_comparison.json",{"protocol_sha256":sha(LOCK),"results":observed,"case_count":len(ids)})
    print(observed,flush=True)


def summarize_code(benchmark,archive):
    results = {}
    for stage in ("code","signature"):
        names = public.cases(benchmark,archive,stage)
        file = REPORT/"long_guard"/f"{stage}.json"
        if not file.exists():
            continue
        actual = collect(file,LOCK,"sha256")
        previous = collect(public.REPORT.parent/"math_guard"/"code_preservation"/f"{stage}.json",
                           public.REPORT.parent/"math_guard"/"code_preservation"/"protocol.json","sha256")
        for group,(_,_,_,_,mode) in names.items():
            new,seed = ({q["id"]:q for q in origin[group]} for origin in (actual,previous))
            if new.keys()!=seed.keys():
                raise ValueError("The code steps are not the original paired archive")
            results[group] = {"seed":sum(q[mode] for q in seed.values()),"candidate":sum(q[mode] for q in new.values()),
                              "exact_tokens_stop":sum((new[k]["tokens"],new[k]["finish"])==(q["tokens"],q["finish"])
                                                     for k,q in seed.items())}
    if results:
        write_json(REPORT/"code_comparison.json",{"protocol_sha256":sha(LOCK),"results":results})
        print(results,flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("group",choices=(*disjoint.GROUPS,"code","signature","report","freeze"))
    cli.add_argument("--role",choices=("long_guard","reverse"),default="long_guard")
    cli.add_argument("--gpu",type=int,default=3)
    args = cli.parse_args()
    base,arith,benchmark,archive = freeze()
    if args.group=="freeze":
        print(sha(LOCK),flush=True)
    elif args.group=="report":
        if all((REPORT/"long_guard"/f"long_guard_{g}.json").is_file() for g in disjoint.GROUPS):
            roles = ["long_guard"]
            if all((REPORT/"reverse"/f"reverse_{g}.json").is_file() for g in disjoint.GROUPS):
                roles.append("reverse")
            summarize_math(roles)
        summarize_code(benchmark,archive)
    else:
        spec = candidate(args.role)
        out, store = REPORT/args.role,WORK/args.role
        out.mkdir(exist_ok=True)
        store.mkdir(exist_ok=True,mode=0o700)
        if args.group in disjoint.GROUPS:
            path = out/f"{args.role}_{args.group}.json"
        else:
            path = out/f"{args.group}.json"
        if path.exists():
            r = fit.READ(path)
            verify(LOCK,r["protocol_sha256"])
            verify(r["raw"],r["sha256"])
            if r.get("checkpoint",r.get("model")) != spec["shards"]:
                raise ValueError("An existing receipt used another physical model")
        else:
            lease = study.EVAL.fit.CORE.old.OLD.linear.WORK.parent/f"cuda{args.gpu}.lease"
            with lease.open("a") as handle:
                fcntl.flock(handle,fcntl.LOCK_EX)
                if args.group in disjoint.GROUPS:
                    with patch.multiple(disjoint, REPORT=out, WORK=store, LOCK=LOCK), patch.object(
                        disjoint, "spec", lambda *_:spec
                    ):
                        disjoint.run(base,arith,args.role,args.group,args.gpu)
                else:
                    with patch.multiple(public,REPORT=out,WORK=store,LOCK=LOCK),patch.object(
                        public.hold,"model_spec",lambda *_:spec
                    ):
                        public.run(base,benchmark,archive,args.gpu,args.group)
