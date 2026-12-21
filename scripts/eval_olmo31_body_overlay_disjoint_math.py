"""Cold-score the exact compact overlay on the same disjoint arithmetic panel."""

import argparse
import fcntl
from pathlib import Path
from unittest.mock import patch

import numpy as np
from tokenizers import Tokenizer

from drydistill.width_search import load_variable
from scripts import eval_olmo31_sparse_body_disjoint_math as check
from scripts.ifeval_run import sha, verify, write_json

OVERLAY = check.public.qk.row.REPORT/"length_aligned_sided_qk"/"static_body_overlay"
OUTPUT = check.REPORT/"compact_comparison.json"


def setup():
    file = OVERLAY/"physical_audit.json"
    p = check.READ(file)
    verify(OVERLAY/"protocol.json",p["protocol_sha256"])
    root = Path(p["checkpoint"])
    return {"path":str(root),"shards":{"model.safetensors":p["model_sha256"]},
            "parameters":p["physical_parameters"],"physical_receipt_sha256":sha(file)}


def load(base, spec, device):
    root = Path(spec["path"])
    for filename,digest in spec["shards"].items():
        verify(root/filename,digest)
    parent = Path(base["models"]["math_forward"]["path"])
    verify(root/"tokenizer.json",sha(parent/"tokenizer.json"))
    token = Tokenizer.from_file(str(root/"tokenizer.json"))
    model = load_variable(root,device)
    if sum(v.numel() for v in model.parameters()) != spec["parameters"]:
        raise ValueError("The cold overlay has a different parameter inventory")
    return model,token


def compare(plan,spec):
    table,refs = {},{}
    roles = ("math_forward","forward","overlay")
    for role in roles:
        table[role] = {}
        for view in check.GROUPS:
            f = check.REPORT/f"{role}_{view}.json"
            r = check.READ(f)
            verify(check.LOCK,r["protocol_sha256"])
            verify(r["raw"],r["sha256"])
            if role=="overlay" and r["checkpoint"]!=spec["shards"]:
                raise ValueError("Disjoint math used the wrong compact overlay")
            table[role][view] = {q["id"]:q["strict"] for q in check.READ(r["raw"])}
            refs[str(f)] = sha(f)
    ids = sorted(table["overlay"][check.GROUPS[0]])
    if any(set(p)!=set(ids) for x in table.values() for p in x.values()):
        raise ValueError("Incomplete corresponding arithmetic cases")
    idx = np.random.default_rng(plan["seed"]).integers(len(ids),size=(plan["resamples"],len(ids)))
    values = {r:100*np.array([[tab[g][k] for k in ids] for g in check.GROUPS]).mean(0) for r,tab in table.items()}
    paired = {}
    for r in roles[:-1]:
        d = values["overlay"]-values[r]
        ci = np.quantile(d[idx].mean(1),[.025,.975]).tolist()
        paired[r] = {"delta_pp":float(d.mean()),"ci95_pp":ci,"passes":ci[0]>=plan["noninferiority_lower_pp"]}
    report = {"protocol_sha256":sha(check.LOCK),"pins":refs,"physical_sha256":spec["physical_receipt_sha256"],
              "counts":{r:{g:sum(q.values()) for g,q in by.items()} for r,by in table.items()},"paired":paired}
    write_json(OUTPUT,report)
    print(report["counts"],paired,flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("group",choices=(*check.GROUPS,"compare"))
    p.add_argument("--gpu",type=int,default=0)
    args = p.parse_args()
    base,plan = check.freeze()
    spec = setup()
    if args.group == "compare":
        compare(plan,spec)
    else:
        lease = check.public.study.EVAL.fit.CORE.old.OLD.linear.WORK.parent/f"cuda{args.gpu}.lease"
        with lease.open("a") as handle:
            fcntl.flock(handle,fcntl.LOCK_EX)
            with patch.object(check,"spec",lambda *_:spec),patch.object(check.public.study,"load",load):
                check.run(base,plan,"overlay",args.group,args.gpu)
