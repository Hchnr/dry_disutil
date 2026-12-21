"""Score the cold Math3.1 forward Q/K student against existing original utility records."""

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np

from drydistill.eval_report import paired_accuracy
from scripts import olmo31_math_forward_exact_qk as model
from scripts import score_olmo31_math_row_transplant_utility as previous
from scripts.ifeval_run import sha,verify,write_json

REPORT=model.REPORT/"original_utility"
LOCK=REPORT/"protocol.json"
RESULT=model.WORK/"original_utility"
ROLE=model.ROLE


def freeze():
    gate=model.READ(model.REPORT/"admission.json")
    artifact=model.READ(model.REPORT/"physical_audit.json")
    if not gate["independent_pass"] or gate["model_sha256"]!=artifact["model_sha256"]:
        raise ValueError("Utility needs one fixed physical artifact that passed independent native text")
    old=previous.freeze()
    path=Path(artifact["checkpoint"])
    verify(path/"model.safetensors",artifact["model_sha256"])
    files={n:{"path":str(path/n),"sha256":sha(path/n)} for n in
           ("config.json","tokenizer.json","mapping.json","model.safetensors")}
    if files["tokenizer.json"]["sha256"]!=old["frozen_files"][previous.ROLE]["tokenizer.json"]["sha256"]:
        raise ValueError("The original utility tokenizer changed")
    pins=(Path(__file__),previous.LOCK,model.LOCK,model.REPORT/"physical_audit.json",model.REPORT/"admission.json")
    new={k:old[k] for k in ("datasets","scorer","settings","gate","reference_outputs")}
    new|={"count":artifact["physical_parameters"],"model_paths":{ROLE:str(path)},"frozen_files":{ROLE:files},
          "sources":{str(p):sha(p) for p in pins},"candidate_model_sha256":artifact["model_sha256"]}
    REPORT.mkdir(parents=True,exist_ok=True)
    if LOCK.exists():
        if model.READ(LOCK)!=new:
            raise ValueError("Native Q/K utility freeze changed")
    else:
        write_json(LOCK,new)
    return new,old


def compare_dense(plan,old):
    ref=previous.result_path(old)
    rng=np.random.default_rng(plan["settings"]["seed"])
    by_task,draws={},[]
    for task in previous.TASKS:
        am,a=previous.gate.checked_runs(plan,RESULT,ROLE,task)
        bm,b=previous.gate.checked_runs(old,ref,previous.ROLE,task)
        if am["protocol"]!=bm["protocol"] or [(x["id"],x["label"]) for x in a]!=[(x["id"],x["label"]) for x in b]:
            raise ValueError("The compact and original positive artifacts do not pair")
        x,y=(np.array([z["correct"] for z in q],dtype=np.int8) for q in (a,b))
        draws.append(paired_accuracy(x,y,plan["settings"]["paired_bootstrap"],rng))
        by_task[task]=previous.interval(draws[-1],plan["gate"]["each_core_task_lower_pp"],float(100*(x-y).mean()))
    mean=previous.interval(np.stack(draws).mean(0),plan["gate"]["macro_accuracy_lower_pp"],
                           float(np.mean([a["delta_pp"] for a in by_task.values()])))
    write_json(REPORT/"paired_dense_forward.json",{"protocol_sha256":sha(LOCK),
               "dense_reference_sha256":sha(previous.LOCK),"by_task":by_task,"macro":mean})


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=("run","report","freeze"))
    cli.add_argument("--device",choices=("cuda:4","cuda:5"),default="cuda:4")
    cli.add_argument("--tasks",nargs="+",choices=previous.TASKS,default=previous.TASKS)
    args=cli.parse_args()
    plan,baseline=freeze()
    with patch.multiple(previous,ROLE=ROLE,REPORT=REPORT,LOCK=LOCK,result_path=lambda _:RESULT):
        if args.stage=="run":
            previous.run(plan,args.tasks,args.device)
        elif args.stage=="report":
            previous.report(plan)
        else:
            print(sha(LOCK),flush=True)
    if args.stage=="report":
        compare_dense(plan,baseline)
