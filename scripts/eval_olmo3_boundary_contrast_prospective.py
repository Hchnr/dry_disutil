"""Pair the sealed independent programs after physical source verification."""

from collections import Counter
from pathlib import Path

import torch

from scripts import fit_olmo3_boundary_teacher_contrast as physical
from scripts.ifeval_run import sha, verify, write_json


prior,experiment = physical.prior,physical.experiment
REPORT=experiment.REPORT
LOCK,BASE,CANDIDATE,PAIRED=(REPORT/f"{name}.json" for name in (
    "prospective_protocol","prospective_student","prospective_contrast","prospective_paired"))


def freeze():
    if LOCK.exists():
        return prior.pinned(LOCK)
    plan=experiment.freeze()
    fit=prior.pinned(physical.FIT)
    admitted=prior.pinned(physical.RELOAD)
    if not fit["published"] or not admitted["gate"]:
        raise ValueError("Independent source verification is required before prospective generation")
    verify(physical.MODEL,fit["pins"][str(physical.MODEL)])
    p=prior.READ(physical.MODEL)
    if plan["model"]["parameters"]!=p["parameters"] or len(fit["rows"])!=2:
        raise ValueError("Physical prospective candidate changes parameter budget or registered contrast rows")
    points=(Path(__file__),experiment.LOCK,physical.LOCK,physical.FIT,physical.RELOAD,physical.MODEL)
    result={"pins":{str(path):sha(path) for path in points},"gpu":plan["test_gpu"],
            "roles":{"student":plan["model"],"teacher_contrast":p},"case_sha256":plan["rosters"][str(experiment.HOLD)]["sha256"],
            "cap":plan["cap"],"stops":plan["stops"],"parameters":p["parameters"],
            "scope":"First reveal independent authored boundary and unrelated controls only after one physical "
                    "candidate passes the original source calibration, full source execution and independent reload. "
                    "Measure all exact same prompt bytes, native greedy B1 and B4 on one GPU, generalization by "
                    "paired strict isolated execution and natural EOS in both shapes. No thresholds or model changes "
                    "after the first prospective token."}
    write_json(LOCK,result)
    return result


def score(plan,path,role,cases,device):
    if path.exists():
        return experiment.rows(path)
    net,tok=prior.model({"models":{role:plan["roles"][role]}},role,device)
    data={}
    for shape in (4,1):
        data[str(shape)]=prior.OLD.generate(net,tok,cases,plan|{"batch":shape})
        print("prospective arm sealed",role,shape,len(cases),flush=True)
    experiment.save(path,data,(LOCK,Path(__file__)))
    return data


def paired(plan,cases):
    old,new=experiment.rows(BASE),experiment.rows(CANDIDATE)
    records=[]
    for i,case in enumerate(cases):
        r={"id":case["id"],"stratum":case["stratum"],"family":case["family"],"shapes":{}}
        for shape in ("1","4"):
            entries=[arm[shape][i] for arm in (old,new)]
            if any(v["id"]!=case["id"] for v in entries):
                raise ValueError("The independent prospective order changed")
            tokens=[experiment.driver.words(v) for v in entries]
            first=next((j,a,b) for j,(a,b) in enumerate(zip(tokens[0],tokens[1])) if a!=b) if (
                tokens[0]!=tokens[1] and any(a!=b for a,b in zip(*tokens))) else None
            r["shapes"][shape]={"strict":[v["strict"] for v in entries],"tokens":list(map(len,tokens)),
                                "eos":[v["terminal"] for v in entries],"same_actions":tokens[0]==tokens[1],
                                "first_difference":first}
        r["strict_both"]=[all(r["shapes"][s]["strict"][j] for s in ("1","4")) for j in range(2)]
        records.append(r)
    summary={}
    for name in ("all","boundary","control"):
        selected=[r for r in records if name=="all" or r["stratum"]==name]
        counts=Counter(tuple(r["strict_both"]) for r in selected)
        summary[name]={"n":len(selected),"strict_both":[sum(r["strict_both"][i] for r in selected) for i in range(2)],
                       "wins":counts[(False,True)],"losses":counts[(True,False)],
                       "shapes":{s:{"strict":[sum(r["shapes"][s]["strict"][i] for r in selected) for i in range(2)],
                                    "tokens":[sum(r["shapes"][s]["tokens"][i] for r in selected) for i in range(2)],
                                    "eos":[sum(r["shapes"][s]["eos"][i] in plan["stops"] for r in selected) for i in range(2)],
                                    "same_actions":sum(r["shapes"][s]["same_actions"] for r in selected)}
                                 for s in ("1","4")}}
    write_json(PAIRED,{"pins":{str(v):sha(v) for v in (LOCK,BASE,CANDIDATE)},"paired":summary,"items":records})
    print(summary,flush=True)


@torch.inference_mode()
def run():
    plan=freeze()
    verify(experiment.HOLD,plan["case_sha256"])
    cases=prior.READ(experiment.HOLD)
    with prior.gpu_lease(plan["gpu"]) as device:
        torch.set_float32_matmul_precision("highest")
        score(plan,BASE,"student",cases,device)
        torch.cuda.empty_cache()
        score(plan,CANDIDATE,"teacher_contrast",cases,device)
    paired(plan,cases)


if __name__=="__main__":
    run()
