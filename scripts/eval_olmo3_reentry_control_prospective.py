"""Compare the admitted physical reentry candidate against the same compressed pupil."""

import argparse
from collections import Counter
from pathlib import Path

from tokenizers import Tokenizer
import torch

from scripts import fit_olmo3_reentry_control as physical
from scripts import olmo3_reentry_author_blind as independent
from scripts.ifeval_run import sha, verify, write_json


study,prior=physical.study,physical.prior
SUPPLEMENT=study.WORK/"author_supplement.json"
AUTH=study.REPORT/"author_supplement_protocol.json"
LOCK,OUT=(study.REPORT/f"{n}.json" for n in ("prospective_protocol","prospective_paired"))


def seal_supplement():
    if AUTH.exists():
        data=prior.pinned(AUTH)
        verify(SUPPLEMENT,data["sha256"])
        return data
    p=study.freeze()
    model=p["model"]
    tok=Tokenizer.from_file(str(Path(model["path"])/"tokenizer.json"))
    existing=prior.READ(study.CAL)+prior.READ(study.HOLD)
    names={row["function"] for row in existing}
    prompt_keys={study.driver.normalize(row["question"]) for row in existing}
    records=[]
    score=study.driver.scoring.source.panel.program_score
    for item in independent.prospective():
        case={k:v for k,v in item.items() if k!="oracle"}
        signature=study.driver.normalize(case["question"])
        if case["function"] in names or signature in prompt_keys or not score(
                case,study.FENCE+"python\n"+item["oracle"]+"\n"+study.FENCE)[0]:
            raise ValueError("Independent writer's fixture overlaps an earlier program or does not execute")
        names.add(case["function"])
        prompt_keys.add(signature)
        prompt=prior.OLD.prior.code_prompt(case)
        records.append(case|{"prompt":prompt,"input_ids":tok.encode(prompt,add_special_tokens=False).ids})
    ids=[q["id"] for q in records]
    if len(records)!=8 or len(set(ids))!=8 or Counter(r["mode"] for r in records)!={"reentry":4,"halt":2,"neutral":2}:
        raise ValueError("The independent writer's prospective scope changed")
    study.driver.scoring.source.fixed.reserved.write_private(SUPPLEMENT,records)
    result={"pins":{str(f):sha(f) for f in (Path(__file__),Path(independent.__file__),study.LOCK)},
            "sha256":sha(SUPPLEMENT),"n":len(records),"assertions":sum(len(r["tests"]) for r in records),
            "scope":"Separate fully independent blind writer supplement. Added after original roster freeze while "
                    "training-only generation was in progress. No access to student/teacher outcomes by this author. "
                    "No candidate fit, source selection or altered acceptance. Both prospective cohorts require "
                    "the same independently authenticated candidate and are scored separately."}
    write_json(AUTH,result)
    return result


def freeze():
    if LOCK.exists():
        return prior.pinned(LOCK)
    own=study.freeze()
    supplement=seal_supplement()
    fit=prior.pinned(physical.FIT)
    gate=prior.pinned(physical.RELOADED)
    if not fit["published"] or not gate["qualified"]:
        raise ValueError("No physical model passed independent native calibration admission")
    model=prior.READ(physical.MODEL)
    if model["parameters"]!=own["model"]["parameters"]:
        raise ValueError("The prospective arm changes the original parameter budget")
    paths=(Path(__file__),study.LOCK,physical.LOCK,physical.FIT,physical.MODEL,physical.RELOADED,AUTH)
    p={"pins":{str(path):sha(path) for path in paths},"roles":{"student":own["model"],"causal":model},
       "cohorts":{"primary":{"file":str(study.HOLD),"sha256":own["rosters"][str(study.HOLD)]["sha256"]},
                  "independent_author":{"file":str(SUPPLEMENT),"sha256":supplement["sha256"]}},
       "parameters":model["parameters"],"cap":own["cap"],"stops":own["stops"],"gpu":3,
       "scope":"Compare one admitted physical candidate against the immutable original on two sealed prospective "
               "rosters. Four related and four control programs in separate fully independently written cohort. "
               "No teacher at inference, no intervention, no model or threshold selection on prospective outcomes. "
               "Primary outcome is strict isolated execution plus natural EOS for each case in both native shapes."}
    write_json(LOCK,p)
    return p


def arm_score(plan,role,cases,device):
    artifact=study.REPORT/f"prospective_{role}.json"
    if artifact.exists():
        return study.saved(artifact)
    model,tok=prior.model({"models":plan["roles"]},role,device)
    results={}
    for name,group in cases.items():
        results[name]={}
        for shape in (4,1):
            rows=prior.OLD.generate(model,tok,group,plan|{"batch":shape})
            results[name][str(shape)]=rows
            print(role,name,shape,"frozen completed outputs",len(rows),flush=True)
    study.store(artifact,results,(LOCK,Path(__file__)))
    return results


def compare(cases,left,right):
    answer={}
    for name,group in cases.items():
        paired=[]
        for i,item in enumerate(group):
            shapes={}
            for s in ("4","1"):
                r=[x[name][s][i] for x in (left,right)]
                if any(old["id"]!=item["id"] for old in r):
                    raise ValueError("The prospective program order changed")
                words=[study.driver.words(x) for x in r]
                shapes[s]={"strict":[z["strict"] for z in r],"counts":list(map(len,words)),"native_eos":[z["terminal"] for z in r],
                           "same":words[0]==words[1],"first_difference":next(((j,a,b) for j,(a,b) in enumerate(
                               zip(words[0],words[1])) if a!=b),None)}
            paired.append({"id":item["id"],"mode":item["mode"],"family":item["family"],"shapes":shapes,
                           "dual":[all(h["strict"][arm] for h in shapes.values()) for arm in (0,1)]})
        counts={}
        for mode in ("all","reentry","halt","neutral"):
            scope=[row for row in paired if mode=="all" or row["mode"]==mode]
            counts[mode]={"n":len(scope),"dual":[sum(row["dual"][i] for row in scope) for i in (0,1)],
                          "wins":sum(row["dual"]==[False,True] for row in scope),
                          "losses":sum(row["dual"]==[True,False] for row in scope),
                          "shapes":{s:{"strict":[sum(r["shapes"][s]["strict"][i] for r in scope) for i in (0,1)],
                                       "delivery":[sum(r["shapes"][s]["counts"][i] for r in scope) for i in (0,1)],
                                       "exact_trajectories":sum(r["shapes"][s]["same"] for r in scope)}
                                    for s in ("4","1")}}
        answer[name]={"counts":counts,"cases":paired}
    return answer


@torch.inference_mode()
def run():
    plan=freeze()
    cases={}
    for key,details in plan["cohorts"].items():
        verify(Path(details["file"]),details["sha256"])
        cases[key]=prior.READ(Path(details["file"]))
    with prior.gpu_lease(plan["gpu"]) as device:
        torch.set_float32_matmul_precision("highest")
        old=arm_score(plan,"student",cases,device)
        new=arm_score(plan,"causal",cases,device)
    result=compare(cases,old,new)
    proofs=(LOCK,study.REPORT/"prospective_student.json",study.REPORT/"prospective_causal.json")
    write_json(OUT,{"pins":{str(path):sha(path) for path in proofs},"paired":result})
    print({k:v["counts"] for k,v in result.items()},flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=("seal_author","compare"))
    args=cli.parse_args()
    if args.stage=="seal_author":
        print(seal_supplement(),flush=True)
    else:
        run()
