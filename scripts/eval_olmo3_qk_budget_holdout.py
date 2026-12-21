"""Run both equal-budget Q/K packages against the same frozen held-out panel."""

import argparse
import fcntl
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scripts import eval_olmo3_qk_restore_holdout as held
from scripts import olmo3_qk_readout_budget as candidates
from scripts.ifeval_run import sha, verify, write_json


REPORT = candidates.REPORT / "heldout_comparison"
WORK = candidates.WORK / "heldout_comparison"
LOCK = REPORT / "protocol.json"
ROLES = (*candidates.ROLES, "restored", "interp75")


def freeze():
    if LOCK.exists():
        plan = held.base.read(LOCK)
        for p,h in plan["pins"].items():
            verify(Path(p),h)
        return plan
    p = held.freeze()
    candidate_files = [candidates.REPORT/f"{name}.json" for name in candidates.ROLES]
    first = held.REPORT/"restored_code_completion.json"
    if first.exists() and any(c.stat().st_mtime_ns >= first.stat().st_mtime_ns for c in candidate_files):
        raise ValueError("Both physical arms must predate the existing first endpoint completion")
    models, counts = dict(p["models"]),dict(p["parameters"])
    for role,path in zip(candidates.ROLES,candidate_files,strict=True):
        receipt = held.base.read(path)
        verify(candidates.LOCK,receipt["protocol_sha256"])
        folder = Path(receipt["path"])
        marked = {"path":str(folder),"shards":{n:h for n,h in receipt["files"].items() if n.endswith(".safetensors")}}
        if held.physical_parameters(marked,True) != receipt["parameters"]:
            raise ValueError("Incorrect physical compressed budget")
        for name,digest in receipt["files"].items():
            if not name.endswith(".safetensors"):
                verify(folder/name,digest)
        verify(folder/"tokenizer.json",sha(Path(p["models"]["interp75"]["path"])/"tokenizer.json"))
        models[role],counts[role] = marked,receipt["parameters"]
    if len({counts[r] for r in candidates.ROLES}) != 1:
        raise ValueError("Arms have different physical parameter totals")
    paths = [Path(__file__),Path(held.__file__),held.LOCK,held.CASES,candidates.LOCK,*candidate_files]
    REPORT.mkdir(parents=True,exist_ok=True)
    WORK.mkdir(parents=True,exist_ok=True)
    lock = {"pins":{str(q):sha(q) for q in paths},"models":models,"parameters":counts,
            "batch":p["batch"],"caps":p["caps"],"context":p["context"],"stops":p["stops"],
            "comparisons":[["readout_budget","kl_budget"],["readout_budget","interp75"],
                           ["kl_budget","interp75"],["readout_budget","restored"],["kl_budget","restored"]],
            "scope":"Supplementary comparison on the existing frozen held-out cohort. Both 4.996% physical "
                    "manifests predate the existing endpoint completion. Exposed development motivated evaluating "
                    "both. This registration reads no existing held-out scores and does not change models or cases.",
            "replicates":20000,"seed":120483}
    write_json(LOCK,lock)
    return lock


def evaluate(plan, role, gpu):
    def native(model, device):
        return held.load_paired_parent_vocab(Path(model["path"]),device),None
    with (held.base.WORK.parent/f"cuda{gpu}.lease").open("r+") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with patch.multiple(held,REPORT=REPORT,WORK=WORK,LOCK=LOCK,GPUS={role:gpu}), patch.object(held.original_loader.native,"load_model",native):
            held.evaluate(plan,role)


def summarize(plan):
    paired = {}
    rng = np.random.default_rng(plan["seed"])
    means, confidence = {}, {}
    for domain, questions in held.base.read(held.CASES).items():
        ordered = [x["id"] for x in questions]
        rows, refs = {}, {}
        for role in ROLES:
            new = role in candidates.ROLES
            meta = held.base.read((REPORT if new else held.REPORT)/f"{role}_{domain}_completion.json")
            verify(LOCK if new else held.LOCK,meta["protocol_sha256"])
            raw = Path(meta["raw_path"])
            verify(raw,meta["raw_sha256"])
            rows[role] = {r["id"]:r for r in held.base.read(raw)["rows"]}
            if set(rows[role]) != set(ordered) or len(ordered)!=meta["n"]:
                raise ValueError("A held-out endpoint does not cover registered cases")
            refs[role] = meta
        bootstrap = rng.integers(0,len(ordered),(plan["replicates"],len(ordered)))
        table = {role:np.array([int(rows[role][k]["strict"]) for k in ordered]) for role in ROLES}
        contrasts = {}
        for a,b in plan["comparisons"]:
            label=f"{a}_minus_{b}"
            delta=table[a]-table[b]
            samples=delta[bootstrap].mean(1)
            contrasts[label] = {"delta_pp":100*delta.mean(),"paired_95ci_pp":(100*np.quantile(samples,[.025,.975])).tolist(),
                                "wins":[i for i,v in zip(ordered,delta,strict=True) if v>0],
                                "losses":[i for i,v in zip(ordered,delta,strict=True) if v<0]}
            means.setdefault(label,[]).append(delta.mean())
            confidence.setdefault(label,[]).append(samples)
        paired[domain] = {"per_role":{r:{"n":len(ordered),"strict":int(table[r].sum()),
                                         "correct":sum(x["correct"] for x in rows[r].values()),
                                         "eos":sum(x["finish"]=="eos" for x in rows[r].values())}
                                      for r in ROLES},"comparisons":contrasts,"verified_raw_receipts":refs}
    macro = {key:{"delta_pp":float(100*np.mean(v)),
                   "paired_95ci_pp":(100*np.quantile(np.mean(confidence[key],axis=0),[.025,.975])).tolist()}
             for key,v in means.items()}
    write_json(REPORT/"paired.json",{"protocol_sha256":sha(LOCK),"domains":paired,"macro":macro})
    print(macro,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role",choices=(*candidates.ROLES,"freeze","summarize"))
    parser.add_argument("--gpu",type=int,default=0)
    args=parser.parse_args()
    p=freeze()
    print("New roles on the frozen cohort",sha(LOCK),flush=True)
    if args.role=="summarize":
        summarize(p)
    elif args.role!="freeze":
        evaluate(p,args.role,args.gpu)
