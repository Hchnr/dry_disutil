"""Freeze new reentry and halt programs and run the compressed pupil naturally."""

import argparse
from collections import Counter
from pathlib import Path

from tokenizers import Tokenizer
import torch

from scripts import eval_olmo3_presence_teacher_frontier as driver
from scripts import eval_olmo3_residue_marker_source as model_source
from scripts import olmo3_reentry_control_prospective as check
from scripts import olmo3_reentry_control_training as author
from scripts import olmo3_presence_transfer_holdout as other_author
from scripts.ifeval_run import sha, verify, write_json


prior,graft=driver.prior,driver.graft
REPORT=driver.REPORT/"reentry_control_flow"
WORK=driver.WORK/"reentry_control_flow"
LOCK,BASE=(REPORT/f"{name}.json" for name in ("protocol","native_source"))
CAL,HOLD=(WORK/f"{name}.json" for name in ("training","prospective"))
FENCE=chr(96)*3


def freeze():
    if LOCK.exists():
        plan=prior.pinned(LOCK)
        for file in (CAL,HOLD):
            verify(file,plan["rosters"][str(file)]["sha256"])
        return plan
    original=prior.pinned(model_source.LOCK)
    admitted=driver.REPORT/"prospective_admission.json"
    if prior.pinned(admitted)["prospective_generation_started"]:
        raise ValueError("Independently authored neutral controls were already exposed")
    model=original["models"][model_source.STUDENT]
    vocab=Path(model["path"])/"tokenizer.json"
    tok=Tokenizer.from_file(str(vocab))
    REPORT.mkdir(parents=True,exist_ok=True)
    WORK.mkdir(parents=True,exist_ok=True,mode=0o700)
    rosters={}
    used, names=set(),set()
    check_code=driver.scoring.source.panel.program_score
    for file,records in ((CAL,[*author.training(),*author.neutral()]),(HOLD,check.prospective())):
        candidate_names={r["function"] for r in records}
        if names&candidate_names or len(records)%4:
            raise ValueError("Training and prospective functions or native groups overlap")
        names.update(candidate_names)
        cases=[]
        for record in records:
            q={k:v for k,v in record.items() if k!="oracle"}
            text=driver.normalize(q["question"])
            if text in used or not check_code(q,FENCE+"python\n"+record["oracle"]+"\n"+FENCE)[0]:
                raise ValueError(f"Duplicate or non-executable fixture: {q['id']}")
            used.add(text)
            prompt=prior.OLD.prior.code_prompt(q)
            cases.append(q|{"prompt":prompt,"input_ids":tok.encode(prompt,add_special_tokens=False).ids})
        driver.scoring.source.fixed.reserved.write_private(file,cases)
        rosters[str(file)]={"n":len(cases),"tests":sum(len(row["tests"]) for row in cases),"sha256":sha(file),
                             "modes":dict(Counter(row["mode"] for row in cases))}
    files=(Path(__file__),Path(author.__file__),Path(check.__file__),Path(other_author.__file__),Path(driver.__file__),
           model_source.LOCK,driver.source.LOCK,admitted,vocab,Path("src/drydistill/code_test.py"),
           Path("src/drydistill/_isolated_python.py"))
    state={"pins":{str(p):sha(p) for p in files},"model":model,"stops":original["stops"],"cap":384,
           "rosters":rosters,"train_gpu":4,"teacher_gpu":3,
           "scope":"Freeze disjoint new source and prospective families before generating. Source uses six paired "
                   "nonmonotone reentry versus explicit halt programs and four neutral guards. The prospective "
                   "eight control-flow functions have the same author but no calibration overlap and are not used for "
                   "fitting. Four unseen neutral functions are by an independent previous author and had remained "
                   "sealed. Model starts at the same compressed residue pupil. No previous reserved scores or "
                   "reference implementations enter decoding. Only a real B1/B4 semantic executable correction "
                   "with same-dose negative or actual teacher contrast enters a physical candidate."}
    write_json(LOCK,state)
    return state


def store(path,data,pins):
    raw=WORK/(path.stem+".raw.json")
    driver.scoring.source.fixed.reserved.write_private(raw,data)
    write_json(path,{"pins":{str(f):sha(f) for f in pins},"raw":str(raw),"raw_sha256":sha(raw)})


def saved(path):
    meta=prior.pinned(path)
    verify(Path(meta["raw"]),meta["raw_sha256"])
    return prior.READ(Path(meta["raw"]))


@torch.inference_mode()
def baseline():
    plan=freeze()
    if BASE.exists():
        return saved(BASE)
    cases=prior.READ(CAL)
    results={}
    with prior.gpu_lease(plan["train_gpu"]) as device:
        torch.set_float32_matmul_precision("highest")
        net,tok=prior.model({"models":{graft.ROLE:plan["model"]}},graft.ROLE,device)
        for shape in (4,1):
            generated=prior.OLD.generate(net,tok,cases,plan|{"batch":shape})
            results[str(shape)]=generated
            print("reentry actual source",shape,dict(Counter(case["mode"] for case,row in zip(
                cases,generated,strict=True) if row["strict"])),flush=True)
    store(BASE,results,(LOCK,Path(__file__)))
    return results


if __name__=="__main__":
    options=argparse.ArgumentParser(description=__doc__)
    options.add_argument("stage",choices=("freeze","baseline"))
    args=options.parse_args()
    if args.stage=="baseline":
        baseline()
    else:
        print(freeze()["rosters"],flush=True)
