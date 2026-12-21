"""Anchor a real teacher at the pupil's validated fallback decision boundary."""

import argparse
from collections import defaultdict
from pathlib import Path

import torch
from tokenizers import Tokenizer

from scripts import audit_olmo3_fallback_memory_forks as earlier
from scripts import audit_olmo3_fallback_operational as operations
from scripts import audit_olmo3_state_control_forks as causal
from scripts.ifeval_run import sha, write_json


study, prior, driver = earlier.study, earlier.prior, earlier.driver
LOCK, DONORS, OUT = [study.receipt(n) for n in ("late_teacher_protocol", "late_teacher_donors", "late_teacher_source")]


def freeze():
    if LOCK.exists():
        return prior.pinned(LOCK)
    mutated = operations.freeze()
    baseline = study.saved("student")
    seen = set()
    targets = []
    for q in mutated["proposals"]:
        i = q["i"]
        natural = [driver.words(baseline[str(b)][i]) for b in (1,4)]
        agreement = next((k for k,(a,b) in enumerate(zip(*natural)) if a!=b),min(map(len,natural)))
        first = next((k for k,(a,b) in enumerate(zip(natural[0],q["tokens"])) if a!=b),None)
        if first is None or first < 8 or first > agreement:
            continue
        for lead in (max(first-4,1),first):
            key = q["id"],lead
            if key in seen:
                continue
            seen.add(key)
            targets.append({"id":q["id"],"index":i,"family":q["family"],"operation":q["label"],
                            "boundary":first,"prefix":natural[0][:lead]})
    refs=(Path(__file__),Path(causal.__file__),study.LOCK,study.receipt("student"),operations.LOCK)
    result={"pins":{str(p):sha(p) for p in refs},"targets":targets,"rank":8,"gap":4.,"max_actions":2,
            "scope":"Static source-only first-write and priority-list mutation verifies the relevant algorithm "
                    "boundary without using any held results. Teach from the native pupil prefix ending four "
                    "tokens before that boundary or exactly at it. Teacher uses ordinary own prompt first, then "
                    "one source example only for a case without a distinct correct teacher candidate. "
                    "Require same-semantic continuation and a true equal-dose negative in both pupil shapes."}
    write_json(LOCK,result)
    return result


def shaped(tok,row,example):
    if example:
        row=row|{"question":row["question"]+" For example, "+row["tests"][0].removeprefix("assert ")+"."}
    text=prior.OLD.prior.code_prompt(row)
    return row|{"prompt":text,"input_ids":tok.encode(text,add_special_tokens=False).ids}


@torch.inference_mode()
def donors(gpu=3):
    if DONORS.exists():
        return study.saved("late_teacher_donors")
    lock,plan=freeze(),study.freeze()
    rows=prior.READ(study.SOURCE)
    receiver=Tokenizer.from_file(str(Path(plan["model"]["path"])/"tokenizer.json"))
    accepted=defaultdict(list)
    attempted=[]
    source=prior.pinned(driver.source.LOCK)
    with prior.gpu_lease(gpu) as device:
        torch.set_float32_matmul_precision("highest")
        teacher,tok=driver.source.open_role(source,"code31",device)
        for example in (False,True):
            candidates=[q for q in lock["targets"] if not example or not accepted.get(q["id"])]
            for group in (candidates[j:j+4] for j in range(0,len(candidates),4)):
                specs=[shaped(tok,rows[q["index"]],example) for q in group]
                heads={i:q["prefix"] for i,q in enumerate(group)}
                result,_=driver.generate(teacher,tok,plan,specs,anchors=heads)
                for lane,q in enumerate(group):
                    got=result[lane]
                    words=driver.words(got)
                    valid=causal.semantic(receiver,rows,q["index"],got) and tok.decode(words)==receiver.decode(words)
                    record=q|{"teacher":"code31","anchor":"late_teacher_example" if example else "late_teacher",
                              "strict":got["strict"],"eligible":valid,"tokens":words}
                    attempted.append(record)
                    if valid and words not in [r["tokens"] for r in accepted[q["id"]]]:
                        accepted[q["id"]].append(record)
                    print("late fallback donor",q["id"],len(q["prefix"]),example,valid,flush=True)
    data={"eligible":dict(accepted),"attempted":attempted}
    study.store("late_teacher_donors",data,(LOCK,))
    return data


@torch.inference_mode()
def release(gpu):
    if OUT.exists():
        return study.saved("late_teacher_source")
    lock=freeze()
    plan=study.freeze()|{"max_rank":lock["rank"],"max_gap":lock["gap"]}
    baseline,cases=study.saved("student"),prior.READ(study.SOURCE)
    eligible=study.saved("late_teacher_donors")["eligible"]
    scans,qualified=[],{}
    with prior.gpu_lease(gpu) as device:
        torch.set_float32_matmul_precision("highest")
        model,tok=prior.model({"models":{"pupil":plan["model"]}},"pupil",device)
        for dose in (1,lock["max_actions"]):
            for key,choices in eligible.items():
                if key in qualified:
                    continue
                for donor in sorted(choices,key=lambda p:(p["anchor"]=="late_teacher_example",-len(p["prefix"]))):
                    by_shape={}
                    for shape in (4,1):
                        row=causal.release_for(model,tok,plan,cases,baseline,donor["index"],shape,donor["tokens"],dose)
                        if row:
                            by_shape[str(shape)]=row
                        if not row.get("release",{}).get("semantic_own_only") or not row.get("foil",{}).get("same_dose"):
                            break
                    proof={"id":key,"family":donor["family"],"teacher":donor["teacher"],"anchor":donor["anchor"],
                           "budget":dose,"states":by_shape,"qualified":causal.accepted(by_shape)}
                    scans.append(proof)
                    print("late fallback pupil",key,donor["anchor"],dose,{s:(r["release"]["actions"],
                          r["release"]["strict"],r.get("foil",{}).get("strict"))
                          for s,r in by_shape.items()},flush=True)
                    if proof["qualified"]:
                        qualified[key]=proof
                        break
    result={"qualified":qualified,"trials":scans}
    study.store("late_teacher_source",result,(LOCK,DONORS))
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("donors","release"))
    p.add_argument("--gpu",type=int,required=True)
    flags=p.parse_args()
    print(list((donors(flags.gpu) if flags.stage=="donors" else release(flags.gpu)).keys()),flush=True)
