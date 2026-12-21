"""Cold-check the sparse body candidate on the original public fusion panels."""

import argparse
import fcntl
from pathlib import Path

import numpy as np
import torch

from scripts import eval_olmo31_static_body_holdout as hold
from scripts import eval_olmo31_transplanted_row_math as public_math
from scripts import olmo31_math_forward_qk_transfer as qk
from scripts import report_olmo31_transplanted_public as original
from scripts.ifeval_run import sha, write_json

phase, study = hold.phase, hold.study
REPORT = hold.REPORT.parent/"observed_competitors"/"public_retention"
WORK = hold.WORK.parent/"observed_competitors"/REPORT.name
LOCK = REPORT/"protocol.json"


def freeze():
    base,_ = hold.freeze()
    plan = qk.freeze()
    archive = public_math.register()
    setup = qk.row.REPORT/"public_comparison.json"
    references = (Path(__file__),hold.LOCK,qk.LOCK,Path(plan["math_cases"]),Path(plan["code_cases"]),
                  public_math.LOCK,setup)
    record = {"pins":{str(f):sha(f) for f in references},"roles":["forward"],
              "scope":"Cold public confirmation of the direct sparse output-row candidate. Use original "
                      "math variants, bare signatures, full program variants and reference checkpoint. "
                      "Report per-case parity and alternate formats separately, without changing the candidate."}
    if LOCK.exists() and phase.READ(LOCK) != record:
        raise ValueError("Public retention protocol changed")
    if not LOCK.exists():
        REPORT.mkdir(exist_ok=True,parents=True)
        WORK.mkdir(exist_ok=True,mode=0o700,parents=True)
        write_json(LOCK,record)
    return base,plan,archive


def cases(plan, archive, study_part):
    if study_part == "math":
        shapes = plan["math_shapes"]
        prompts = phase.READ(plan["math_cases"])
        return {g:(prompts[g],shapes[g],"math_canonical",public_math.packets(archive,"math_forward",g),"strict")
                for g in qk.MATH_GROUPS}
    if study_part == "signature":
        key = "code_completion"
        prompt = public_math.evaluation.prompts("official")[key]
        old,_ = original.collect("math_forward",key,original.signature.REPORT/"official"/"math_forward",
                                 original.signature.LOCK,archive["fixed"]["math_forward"],prompt)
        return {key:(prompt,archive["shape"]["official"][key],key,old,"correct")}
    refs = qk.code_reference(plan)
    prompts = phase.READ(plan["code_cases"])["official"]
    return {g:(prompts[g],plan["code_shape"],"code_closed",{r["id"]:r for r in refs[g]},"strict")
            for g in qk.CODE_GROUPS}


@torch.inference_mode()
def run(base, plan, archive, gpu, part):
    d = torch.device(f"cuda:{gpu}")
    torch.cuda.set_device(d)
    torch.backends.cuda.matmul.allow_tf32 = False
    spec = hold.model_spec(base,"forward")
    model,tok = study.load(base,spec,d)
    panels = cases(plan,archive,part)
    output, metrics = {}, {}
    b = base["batch"]
    for group,(items,shape,judge,old,criterion) in panels.items():
        p = base | {"shape":{judge:shape}}
        if any(tok.encode(q["prompt"],add_special_tokens=False).ids != q["input_ids"] for q in items):
            raise ValueError("The cold model changed the original public tokenizer input")
        rows = [q for i in range(0,len(items),b)
                for q in public_math.evaluation.native.packet(model,tok,items[i:i+b],p,judge)]
        if len(rows) != len(old) or {q["id"] for q in rows} != set(old):
            raise ValueError("Public outcomes failed exact case pairing")
        output[group] = rows
        shifts = np.array([int(q[criterion])-int(old[q["id"]][criterion]) for q in rows])
        random = np.random.default_rng(87201)
        draws = random.integers(len(shifts),size=(30000,len(shifts)))
        metrics[group] = {"cases":len(rows),"anchor":sum(q[criterion] for q in old.values()),
                          "forward":sum(q[criterion] for q in rows),
                          "exact":sum((q["tokens"],q["finish"])==(old[q["id"]]["tokens"],old[q["id"]]["finish"])
                                      for q in rows),
                          "gains":int((shifts>0).sum()),"losses":int((shifts<0).sum()),
                          "paired_pp":100*float(shifts.mean()),
                          "ci95_pp":np.quantile(100*shifts[draws].mean(1),[.025,.975]).tolist()}
        print(part,group,metrics[group],flush=True)
    raw = WORK/f"{part}.json"
    phase.SAVE(raw,output)
    write_json(REPORT/f"{part}.json",{"protocol_sha256":sha(LOCK),"model":spec["shards"],
                                     "counts":metrics,"raw":str(raw),"sha256":sha(raw)})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("part",choices=("freeze","math","signature","code"))
    cli.add_argument("--gpu",type=int,default=2)
    args = cli.parse_args()
    base,plan,archive = freeze()
    if args.part == "freeze":
        print(sha(LOCK),flush=True)
    else:
        lease = study.EVAL.fit.CORE.old.OLD.linear.WORK.parent/f"cuda{args.gpu}.lease"
        with lease.open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            run(base,plan,archive,args.gpu,args.part)
