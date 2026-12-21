"""Freeze paired arithmetic-boundary programs and score the fixed student."""

import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path

from tokenizers import Tokenizer
import torch

from scripts import eval_olmo3_presence_teacher_frontier as driver
from scripts import eval_olmo3_residue_marker_source as checkpoint
from scripts import olmo3_boundary_contrast_programs as author
from scripts.ifeval_run import sha, verify, write_json


prior, graft = driver.prior,driver.graft
REPORT,WORK = driver.REPORT/"boundary_teacher_contrast",driver.WORK/"boundary_teacher_contrast"
LOCK, BASE = (REPORT/f"{name}.json" for name in ("protocol","training_native"))
CAL,HOLD = (WORK/f"{name}.json" for name in ("train","prospective"))
FENCE = chr(96)*3


def freeze():
    if LOCK.exists():
        p=prior.pinned(LOCK)
        for path in (CAL,HOLD):
            verify(path,p["rosters"][str(path)]["sha256"])
        return p
    existing=prior.pinned(checkpoint.LOCK)
    model=existing["models"][checkpoint.STUDENT]
    student=Tokenizer.from_file(str(Path(model["path"])/"tokenizer.json"))
    verification=driver.scoring.source.panel.program_score
    REPORT.mkdir(parents=True,exist_ok=True)
    WORK.mkdir(parents=True,exist_ok=True,mode=0o700)
    inventories,source_oracles={},{}
    names,seen_text=set(),set()
    for file,fixtures in ((CAL,author.training()),(HOLD,author.prospective())):
        cases=[]
        roster={q["function"] for q in fixtures}
        if names&roster:
            raise ValueError("A training program name appears in a prospective function")
        names|=roster
        for record in fixtures:
            case={k:v for k,v in record.items() if k!="oracle"}
            norm=driver.normalize(case["question"])
            if norm in seen_text:
                raise ValueError("The comparison rosters contain repeated prompts")
            seen_text.add(norm)
            if not verification(case,FENCE+"python\n"+record["oracle"]+"\n"+FENCE)[0]:
                raise ValueError(f"Independent reference failed isolated tests for {case['id']}")
            source_oracles[case["id"]]=sha256(record["oracle"].encode()).hexdigest()
            p=prior.OLD.prior.code_prompt(case)
            cases.append(case|{"prompt":p,"input_ids":student.encode(p,add_special_tokens=False).ids})
        if len(cases)%4:
            raise ValueError("Each B4 group must be a real four-lane group")
        driver.scoring.source.fixed.reserved.write_private(file,cases)
        inventories[str(file)]={"sha256":sha(file),"n":len(cases),"tests":sum(len(q["tests"]) for q in cases),
                                 "strata":dict(Counter(q["stratum"] for q in cases))}
    files=(Path(__file__),Path(author.__file__),Path(driver.__file__),checkpoint.LOCK,driver.source.LOCK,
           Path(model["path"])/"tokenizer.json",Path("src/drydistill/code_test.py"),Path("src/drydistill/_isolated_python.py"))
    p={"pins":{str(path):sha(path) for path in files},"rosters":inventories,"reference_oracles":source_oracles,
       "model":model,"train_gpu":4,"test_gpu":3,"cap":384,"stops":existing["stops"],
       "scope":"Independent strict/inclusive specification pairs around arithmetic eligibility in different programs. "
               "Program oracles only validate fixed assertions, and are unavailable to the decode or fitting stage. "
               "Freeze named calibration and prospectively authored disjoint programs prior to either model output. "
               "Never use existing reserved residue, orientation, or presence panels in fit."}
    write_json(LOCK,p)
    return p


def rows(path):
    receipt=prior.pinned(path)
    verify(Path(receipt["raw"]),receipt["raw_sha256"])
    return prior.READ(Path(receipt["raw"]))


def save(path,data,pins):
    raw=WORK/(path.stem+".raw.json")
    driver.scoring.source.fixed.reserved.write_private(raw,data)
    write_json(path,{"pins":{str(path):sha(path) for path in pins},"raw":str(raw),"raw_sha256":sha(raw)})


@torch.inference_mode()
def baseline():
    plan=freeze()
    if BASE.exists():
        return rows(BASE)
    raw=prior.READ(CAL)
    scores={}
    with prior.gpu_lease(plan["train_gpu"]) as device:
        torch.set_float32_matmul_precision("highest")
        net,tok=prior.model({"models":{graft.ROLE:plan["model"]}},graft.ROLE,device)
        for shape in (4,1):
            scores[str(shape)]=prior.OLD.generate(net,tok,raw,plan|{"batch":shape})
            print("boundary source native",shape,sum(r["strict"] for r in scores[str(shape)]),len(raw),flush=True)
    save(BASE,scores,(LOCK,Path(__file__)))
    return scores


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=("freeze","baseline"))
    args=cli.parse_args()
    plan=freeze()
    if args.stage=="baseline":
        baseline()
    else:
        print(plan["rosters"],flush=True)
