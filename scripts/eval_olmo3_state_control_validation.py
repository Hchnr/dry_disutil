"""Run the preregistered independent-author control-flow panel on one admitted model."""

import argparse
from collections import Counter
from pathlib import Path

from tokenizers import Tokenizer
import torch

from scripts import eval_olmo3_state_control as study
from scripts import olmo3_state_control_author_blind as authored
from scripts.ifeval_run import sha, verify, write_json


prior=study.prior
LOCK=study.receipt("author_blind_protocol")
CASES=study.WORK/"author_blind.json"
REGISTER=study.receipt("author_blind_registration")
OUT=study.receipt("author_blind_paired")


def freeze():
    if LOCK.exists():
        info=prior.pinned(LOCK)
        verify(CASES,info["cases_sha256"])
        return info
    protocol=study.freeze()
    vocab=Path(protocol["model"]["path"])/"tokenizer.json"
    tok=Tokenizer.from_file(str(vocab))
    old=prior.READ(study.CAL)+prior.READ(study.previous.CAL)+prior.READ(study.previous.HOLD)+prior.READ(study.parent.SUPPLEMENT)
    names={r["function"] for r in old}
    prompts={study.driver.normalize(r["question"]) for r in old}
    cases=[]
    for raw in authored.prospective():
        row={k:v for k,v in raw.items() if k!="oracle"}
        name=row["function"]
        key=study.driver.normalize(row["question"])
        if (name in names or key in prompts or len(set(row["tests"]))!=8 or not
            study.driver.scoring.source.panel.program_score(row,study.previous.FENCE+"python\n"+
                                                             raw["oracle"]+"\n"+study.previous.FENCE)[0]):
            raise ValueError(f"Duplicate or independently invalid test {row['id']}")
        names.add(name)
        prompts.add(key)
        prompt=prior.OLD.prior.code_prompt(row)
        row["author_stratum"]=row["mode"]
        if row["mode"] not in {"halt","neutral"}:
            row["mode"]="reentry"
        cases.append(row|{"prompt":prompt,"input_ids":tok.encode(prompt,add_special_tokens=False).ids})
    if len(cases)!=8 or len({r["id"] for r in cases})!=8 or Counter(r["mode"] for r in cases)!={"reentry":6,"halt":1,"neutral":1}:
        raise ValueError("Independent author's preset control-flow roster changed")
    study.driver.scoring.source.fixed.reserved.write_private(CASES,cases)
    pins=(Path(__file__),Path(authored.__file__),study.LOCK,vocab)
    result={"pins":{str(p):sha(p) for p in pins},"cases_sha256":sha(CASES),"n":len(cases),"assertions":64,
            "authors":"Rank256 authored all eight without seeing our new source, candidate, or output. Frozen before any fit "
                      "or this panel's generation. Native future B1/B4 on the same GPU. No case may inform the fit."}
    write_json(LOCK,result)
    return result


def register():
    if REGISTER.exists():
        return prior.pinned(REGISTER)
    from scripts import fit_olmo3_state_control as physical

    p=study.freeze()
    held=freeze()
    free=prior.pinned(physical.FREE)
    fit=prior.pinned(physical.FIT)
    artifact=prior.READ(physical.MODEL)
    if (not free["qualified"] or not fit["published"] or free["new_repairs"]<2 or
        artifact["parameters"]!=p["model"]["parameters"]):
        raise ValueError("No equal-parameter physical candidate has achieved the new source and retention gates")
    pins=(LOCK,study.LOCK,physical.LOCK,physical.FIT,physical.FREE,physical.MODEL)
    result={"pins":{str(v):sha(v) for v in pins},"roles":{"student":p["model"],"causal":artifact},
            "parameters":artifact["parameters"],"cap":p["cap"],"stops":p["stops"],"gpu":3,"test_sha256":held["cases_sha256"]}
    write_json(REGISTER,result)
    return result


@torch.inference_mode()
def run():
    if OUT.exists():
        return prior.pinned(OUT)
    p=register()
    verify(CASES,p["test_sha256"])
    rows=prior.READ(CASES)
    records={}
    with prior.gpu_lease(p["gpu"]) as device:
        torch.set_float32_matmul_precision("highest")
        for role in p["roles"]:
            tag=f"blind_native_{role}"
            raw=study.receipt(tag)
            if raw.exists():
                records[role]=study.saved(raw)
                continue
            net,tok=prior.model({"models":p["roles"]},role,device)
            records[role]={"author":{}}
            for s in (4,1):
                records[role]["author"][str(s)]=prior.OLD.generate(net,tok,rows,p|{"batch":s})
            study.store(tag,records[role],(REGISTER,LOCK,Path(__file__)))
            del net
            torch.cuda.empty_cache()
    answer=study.parent.compare({"author":rows},records["student"],records["causal"])
    deps=(REGISTER,LOCK,study.receipt("blind_native_student"),study.receipt("blind_native_causal"))
    result={"pins":{str(f):sha(f) for f in deps},"paired":answer}
    write_json(OUT,result)
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("freeze","compare"))
    args=parser.parse_args()
    print((freeze() if args.stage=="freeze" else run()),flush=True)
