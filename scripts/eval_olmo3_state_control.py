"""Pin and evaluate source-only state control on the admitted compact reentry pupil."""

import argparse
from collections import Counter
from pathlib import Path

from tokenizers import Tokenizer
import torch

from scripts import eval_olmo3_reentry_control_prospective as parent
from scripts import olmo3_state_control_training as fixture
from scripts.ifeval_run import sha, verify, write_json


prior,previous=parent.prior,parent.study
driver=previous.driver
REPORT,WORK=previous.REPORT/"state_control",previous.WORK/"state_control"
LOCK,CAL=REPORT/"source_protocol.json",WORK/"source.json"
CAP=256


def receipt(name):
    return REPORT/f"{name}.json"


def saved(path):
    return previous.saved(path)


def store(name, data, dependencies):
    raw=WORK/f"{name}.raw.json"
    driver.scoring.source.fixed.reserved.write_private(raw, data)
    write_json(receipt(name),{"pins":{str(p):sha(p) for p in dependencies},"raw":str(raw),"raw_sha256":sha(raw)})


def freeze():
    if LOCK.exists():
        plan=prior.pinned(LOCK)
        verify(CAL,plan["calibration_sha256"])
        return plan
    gate=prior.pinned(parent.physical.RELOADED)
    old=parent.freeze()
    if not gate["qualified"]:
        raise ValueError("The preceding exact compact physical model has no admission receipt")
    for directory in (REPORT,WORK):
        directory.mkdir(parents=True,exist_ok=True,mode=0o700)
    model=old["roles"]["causal"]
    vocab=Path(model["path"])/"tokenizer.json"
    tok=Tokenizer.from_file(str(vocab))
    raw=fixture.cases()
    known=prior.READ(previous.CAL)+prior.READ(previous.HOLD)+prior.READ(parent.SUPPLEMENT)
    names={r["function"] for r in known}
    existing={driver.normalize(r["question"]) for r in known}
    score=driver.scoring.source.panel.program_score
    records=[]
    for entry in raw:
        q={k:v for k,v in entry.items() if k!="oracle"}
        key=driver.normalize(q["question"])
        if (q["function"] in names or key in existing or len(q["tests"])!=8 or len(set(q["tests"]))!=8 or
            not score(q,previous.FENCE+"python\n"+entry["oracle"]+"\n"+previous.FENCE)[0]):
            raise ValueError(f"Overlapping or invalid calibration case {q['id']}")
        existing.add(key)
        prompt=prior.OLD.prior.code_prompt(q)
        records.append(q|{"prompt":prompt,"input_ids":tok.encode(prompt,add_special_tokens=False).ids})
    if len(records)!=16 or len({r["id"] for r in records})!=16 or not all(
            x["pair"]==y["pair"] and (x["mode"],y["mode"])==("related","inverse")
            for x,y in zip(records[::2],records[1::2],strict=True)):
        raise ValueError("The registered eight reciprocal pairs changed")
    driver.scoring.source.fixed.reserved.write_private(CAL,records)
    dependencies=(Path(__file__),Path(fixture.__file__),Path(driver.__file__),parent.LOCK,parent.physical.MODEL,
                  parent.physical.RELOADED,parent.OUT,driver.source.LOCK,vocab)
    result={"pins":{str(p):sha(p) for p in dependencies},"model":model,"stops":old["stops"],"cap":CAP,
            "calibration_sha256":sha(CAL),"cases":len(records),"assertions":sum(len(r["tests"]) for r in records),
            "family_counts":dict(Counter(q["family"] for q in records)),"gpu":{"student":4,"teacher":3},
            "scope":"New eight reciprocal source-only pairs. Never fit on prior held successes except carry them as "
                    "strict unchanged regression constraints, and never use the new independent author data for choice. "
                    "Full native BF16 B1 and B4 paired. Real all-tests pass plus natural EOS. Diagnose prior/current state, "
                    "latest versus best, returned index versus value, and unconditional progress."}
    write_json(LOCK,result)
    return result


@torch.inference_mode()
def natural(plan,role):
    if receipt(role).exists():
        return saved(receipt(role))
    cases=prior.READ(CAL)
    comparison={}
    with prior.gpu_lease(plan["gpu"]["student" if role=="student" else "teacher"]) as device:
        torch.set_float32_matmul_precision("highest")
        if role=="student":
            model,tok=prior.model({"models":{role:plan["model"]}},role,device)
        else:
            model,tok=driver.source.open_role(prior.pinned(driver.source.LOCK),role,device)
        for shape in ((4,1) if role=="student" else (4,)):
            result=prior.OLD.generate(model,tok,cases,plan|{"batch":shape})
            comparison[str(shape)]=result
            print(role,shape,[r["id"] for r in result if r["strict"]],flush=True)
    store(role,comparison,(LOCK,Path(__file__)))
    return comparison


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("freeze","student","code31","think"))
    args=parser.parse_args()
    plan=freeze()
    if args.stage!="freeze":
        natural(plan,args.stage)
    else:
        print(plan["family_counts"],flush=True)
