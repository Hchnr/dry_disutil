"""Combine two disjoint frozen cohorts for one fixed compact-fusion checkpoint."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


ROOT=Path("reports/delta_geometry/olmo3_think_complementarity")
COHORTS={
    "76":ROOT/"physical_compression_transfer_readout_budget"/"heldout_comparison",
    "100":ROOT/"physical_compression_transfer_kl_budget_fresh_holdout",
}
REPORT=ROOT/"physical_compression_transfer_kl_replication"
LOCK=REPORT/"protocol.json"
ROLES=("kl_budget","interp75")
DOMAINS=("math","code")


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open("rb") as inp:
        return hashlib.file_digest(inp,"sha256").hexdigest()


def write(path,payload):
    stage=path.with_suffix(".creating")
    stage.write_text(json.dumps(payload,indent=2,ensure_ascii=False)+"\n")
    stage.replace(path)


def freeze():
    if LOCK.exists():
        plan=read(LOCK)
        if any(sha(Path(f))!=h for f,h in plan["pins"].items()):
            raise ValueError("A frozen source changed")
        return plan
    files={k:r/"protocol.json" for k,r in COHORTS.items()}
    a,b=(read(f) for f in files.values())
    for role in ROLES:
        if a["models"][role]["shards"]!=b["models"][role]["shards"] or a["parameters"][role]!=b["parameters"][role]:
            raise ValueError("Different physical models between expected replicates")
    plan={"pins":{str(f):sha(f) for f in (Path(__file__),*files.values())},"cohorts":{k:str(r) for k,r in COHORTS.items()},
          "reps":20000,"seed":241187,"scope":"Descriptive replication for the same checkpoint on two separately "
          "frozen non-overlapping cohorts. The newer standalone predeclared margin is the confirmatory result "
          "within this study; its original scoring is unchanged. For pooled summaries, weight each item equally "
          "within its domain and math/code equally, resampling within each cohort and domain. Earlier results "
          "were available. Do not treat the pooled interval as prospective non-inferiority."}
    REPORT.mkdir(parents=True,exist_ok=True)
    write(LOCK,plan)
    return plan


def pair(plan,label,domain):
    path=Path(plan["cohorts"][label])
    rows,references={},{}
    for r in ROLES:
        meta=read(path/f"{r}_{domain}_completion.json")
        raw=Path(meta["raw_path"])
        if sha(raw)!=meta["raw_sha256"] or sha(path/"protocol.json")!=meta["protocol_sha256"]:
            raise ValueError(f"Broken completion receipt: {label}/{r}/{domain}")
        rows[r]={x["id"]:x for x in read(raw)["rows"]}
        if len(rows[r])!=meta["n"]:
            raise ValueError("Unexpected number of original outputs")
        references[r]=meta["raw_sha256"]
    ids=sorted(rows[ROLES[0]])
    if ids!=sorted(rows[ROLES[1]]):
        raise ValueError("Mismatched original case IDs")
    a,b=[np.array([int(rows[r][k]["strict"]) for k in ids]) for r in ROLES]
    return ids,a,b,references


def report(plan):
    rng=np.random.default_rng(plan["seed"])
    results={}
    macro_draws=[]
    for domain in DOMAINS:
        seen=set()
        outcomes={}
        pooled=0
        n=0
        counts=dict.fromkeys(ROLES,0)
        for label in COHORTS:
            ids,a,b,refs=pair(plan,label,domain)
            if seen.intersection(ids):
                raise ValueError("Overlapping case IDs between cohorts")
            seen.update(ids)
            delta=a-b
            draws=rng.integers(0,len(ids),(plan["reps"],len(ids)))
            pooled+=delta[draws].sum(1)
            score={r:int(x.sum()) for r,x in zip(ROLES,(a,b),strict=True)}
            for r in ROLES:
                counts[r]+=score[r]
            n+=len(ids)
            outcomes[label]={"n":len(ids),"strict":score,"wins":int((delta>0).sum()),"losses":int((delta<0).sum()),
                             "raw_sha256":refs,"delta_pp":100*float(delta.mean()),
                             "ci95_pp":(100*np.quantile(delta[draws].mean(1),[.025,.975])).tolist()}
        macro_draws.append(pooled/n)
        results[domain]={"per_cohort":outcomes,"pooled":{"n":n,"strict":counts,
                  "delta_pp":100*(counts[ROLES[0]]-counts[ROLES[1]])/n,
                  "ci95_pp":(100*np.quantile(pooled/n,[.025,.975])).tolist()}}
    result={"protocol_sha256":sha(LOCK),"domains":results,
            "descriptive_macro":{"delta_pp":float(np.mean([v["pooled"]["delta_pp"] for v in results.values()])),
                                 "ci95_pp":(100*np.quantile(np.mean(macro_draws,axis=0),[.025,.975])).tolist()}}
    write(REPORT/"pooled.json",result)
    print(result["descriptive_macro"],flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("operation",choices=("freeze","report"))
    args=ap.parse_args()
    p=freeze()
    if args.operation=="report":
        report(p)
    else:
        print("Frozen replication comparison",sha(LOCK),flush=True)
