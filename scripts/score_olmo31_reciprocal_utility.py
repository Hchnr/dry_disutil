"""Score the exact reciprocal OLMo checkpoint on the original 14,256 common tasks."""

import argparse
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

from scripts import olmo31_reciprocal_rope_gains as screen
from scripts import prepare_olmo31_reciprocal_formal as formal
from scripts import score_olmo31_donor_utility as previous
from scripts.ifeval_run import sha, verify, write_json

REPORT=screen.REPORT/"utility"
RESULT=screen.RAW/"utility"
LOCK=REPORT/"protocol.json"
TASKS=("piqa","arc_easy","hellaswag")
ROLE=formal.ROLE
read=screen.read


def checked():
    p=read(LOCK)
    for section in ("sources","reference_outputs"):
        for path,digest in p[section].items():
            verify(Path(path),digest)
    return p


def freeze():
    if LOCK.exists():
        return checked()
    protocol=read(formal.LOCK)
    receipt=read(formal.CHECKPOINT)
    verify(formal.CHECKPOINT,protocol["candidates"][ROLE]["receipt_sha256"])
    model=Path(receipt["path"])
    if receipt["weights_sha256"]!=protocol["candidates"][ROLE]["weights_sha256"]:
        raise ValueError("Common and original specialty checkpoints differ")
    prior=read(previous.LOCK)
    pub=read(previous.reference.canonical.REFERENCE)
    code=read(previous.reference.LOCK)
    if tuple(prior["datasets"])!=TASKS or tuple(pub["gate"]["macro_tasks"])!=TASKS:
        raise ValueError("Exact public utility tasks changed")
    if sum(p["documents"] for p in prior["datasets"].values())!=14256:
        raise ValueError("Expected exact 14,256 original questions")
    refs=prior["reference_outputs"]
    for path,digest in refs.items():
        verify(Path(path),digest)
    sources=[Path(__file__),formal.LOCK,formal.CHECKPOINT,previous.LOCK,Path(previous.__file__),
             previous.reference.LOCK,previous.reference.canonical.REFERENCE,Path(previous.gate.__file__),
             *previous.reference.canonical.SOURCES]
    for path in (Path("src/drydistill/eval_score.py"),Path("src/drydistill/olmo_rope.py")):
        actual=sha(path)
        if actual!=prior["scorer"][str(path)] or actual!=pub["scorer"][str(path)] or actual!=code["scorer"][str(path)]:
            raise ValueError(f"Fresh runtime is incompatible with cached controls: {path}")
    for task,p in prior["datasets"].items():
        verify(Path(p["file"]["path"]),p["file"]["sha256"])
        if pub["datasets"][task]!=p or code["datasets"][task]!=p:
            raise ValueError(f"Cached controls are from different input records for {task}")
    model_metadata={n:{"path":str(model/n),"sha256":receipt["native_metadata"][n]}
                    for n in ("config.json","tokenizer.json")}
    for x in model_metadata.values():
        verify(Path(x["path"]),x["sha256"])
    plan={"model_paths":{ROLE:str(model)},"frozen_files":{ROLE:model_metadata},
          "datasets":prior["datasets"],"scorer":prior["scorer"],"settings":prior["settings"],
          "gate":pub["gate"],"checkpoint_sha256":receipt["weights_sha256"],"count":receipt["parameters"],
          "sources":{str(p):sha(p) for p in sorted(set(sources))},"reference_outputs":refs,
          "scope":"Exactly the original 14,256 PIQA, ARC-Easy, and HellaSwag rows. "
                  "Use preexisting immutable public base for admission and immutable Code3.1 as a paired comparison. "
                  "Specialty model and common model share the physical BF16 weight SHA; no fitting or selection."}
    REPORT.mkdir(parents=True,exist_ok=True)
    write_json(LOCK,plan)
    print("locked original common",sha(LOCK),flush=True)
    return plan


def evaluate(tasks,device):
    p=freeze()
    model=Path(p["model_paths"][ROLE])
    verify(model/"model.safetensors",p["checkpoint_sha256"])
    cfg=p["settings"]
    for task in tasks:
        if (RESULT/task/ROLE/"collected.json").exists():
            previous.gate.checked_runs(p,RESULT,ROLE,task)
            print("already complete",task,flush=True)
            continue
        args=[sys.executable,"scripts/compression_nll.py","--task",task,
              "--data",str(previous.reference.canonical.DATA),"--device",device,
              "--context",str(cfg["context_length"]),"--tokens-per-batch",str(cfg["tokens_per_batch"]),
              "--logits-chunk",str(cfg["logits_chunk"]),"--output",str(RESULT/task),
              "--olmo-layer-rope","--fused","--models",f"{ROLE}={model}"]
        subprocess.run(args,check=True)
        _,rows=previous.gate.checked_runs(p,RESULT,ROLE,task)
        print("verified native candidate",task,len(rows),flush=True)


def report():
    p=freeze()
    with patch.multiple(previous,REPORT=REPORT,LOCK=LOCK,RESULT=RESULT,ROLE=ROLE,freeze=lambda:p):
        previous.report()
    raw=read(REPORT/"scores.json")
    public=raw["results"]["public_base"]
    counts={}
    hashes={}
    roots={ROLE:(p,RESULT,ROLE),"public_base":(read(previous.reference.canonical.REFERENCE),previous.PUBLIC,"teacher"),
           "code31":(read(previous.reference.LOCK),previous.reference.RESULT,"teacher")}
    for task in TASKS:
        hashes[task]={}
        counts[task]={}
        for key,(protocol,root,alias) in roots.items():
            _,items=previous.gate.checked_runs(protocol,root,alias,task)
            counts[task][key]={"correct":sum(r["correct"] for r in items),"total":len(items)}
            hashes[task][key]=sha(root/task/alias/f"{task}.jsonl")
        hashes[task]["candidate_metadata"]=sha(RESULT/task/ROLE/"collected.json")
    summary={"protocol_sha256":sha(LOCK),"paired_scores_sha256":sha(REPORT/"scores.json"),
             "checkpoint_sha256":p["checkpoint_sha256"],"admitted_common_gate":all(x["gate"] for x in public.values()),
             "dimensions":public,"counts":counts,"raw_sha256":hashes}
    write_json(REPORT/"decision.json",summary)
    print("original public utility gate",summary["admitted_common_gate"],counts,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=("freeze","run","report"))
    parser.add_argument("--tasks",nargs="+",choices=TASKS,default=TASKS)
    parser.add_argument("--device",default="cuda:4")
    args=parser.parse_args()
    if args.stage=="run":
        evaluate(args.tasks,args.device)
    else:
        {"freeze":freeze,"report":report}[args.stage]()
