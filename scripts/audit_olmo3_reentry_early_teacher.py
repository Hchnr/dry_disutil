"""Find whole correct teacher completions after real early loop prefixes."""

from pathlib import Path
import re

from tokenizers import Tokenizer
import torch

from scripts import audit_olmo3_reentry_control_forks as witness
from scripts.ifeval_run import sha, write_json


study,driver,prior=witness.study,witness.driver,witness.prior
LOCK,RESULT=(study.REPORT/f"{name}.json" for name in ("early_teacher_protocol","early_teacher_forks"))


def loop_prefix(tok,case,words):
    found=driver.body_anchor(tok,case,words)
    if not found:
        return {}
    result={"signature":found}
    for j in range(len(found)+1,min(len(words),len(found)+72)):
        suffix=tok.decode(words[len(found):j],skip_special_tokens=False)
        lines=suffix.splitlines()
        if len(lines)>7:
            break
        if re.search(r"(?m)^\s*(?:for|while) .*:\s*\n[ \t]*$",suffix):
            result["loop_header"]=words[:j]
            break
    return result


def freeze():
    if LOCK.exists():
        return prior.pinned(LOCK)
    plan=study.freeze()
    cases=prior.READ(study.CAL)
    raw=study.saved(study.BASE)
    tokenizer=Tokenizer.from_file(str(Path(plan["model"]["path"])/"tokenizer.json"))
    selected=[]
    for i,q in enumerate(cases):
        if q["mode"]!="reentry" or any(raw[str(s)][i]["strict"] for s in (4,1)):
            continue
        rows={str(s):raw[str(s)][i] for s in (4,1)}
        early=loop_prefix(tokenizer,q,rows["4"]["tokens"])
        for name,lead in early.items():
            if rows["1"]["tokens"][:len(lead)]!=lead:
                continue
            start=i-i%4
            selected.append({"id":q["id"],"pair":q["pair"],"index":i,"kind":name,"shape4_group":cases[start:start+4],
                             "shape4_lane":i%4,"anchors":[driver.words(row)[:len(lead)] for row in raw["4"][start:start+4]],
                             "shared_prefix":lead,"native":rows})
    paths=(Path(__file__),Path(witness.__file__),study.LOCK,study.BASE,witness.LOCK,driver.source.LOCK)
    result={"pins":{str(f):sha(f) for f in paths},"gpu":3,"anchors":selected,"teacher_order":["think","code31"],
            "scope":"Only frozen failed reentry training. At most two exact B1/B4-shared native student states "
                    "per program: immediate function signature and the first completed loop declaration. "
                    "Original B4 siblings are held to their true tokens through the probe. Teachers continue "
                    "freely from these historical prefixes; only complete and strictly executable donor paths "
                    "can propose an actual first differing action. Fit gating still requires original near rank "
                    "and logit distance, one real action, then natural student EOS and all assertions in both "
                    "shapes, with existing same-dose foil."}
    write_json(LOCK,result)
    print("early native prefixes",[(r["id"],r["kind"],len(r["shared_prefix"])) for r in selected],flush=True)
    return result


@torch.inference_mode()
def run():
    plan=freeze()
    config=study.freeze()
    if RESULT.exists():
        return study.saved(RESULT)
    original=prior.pinned(driver.source.LOCK)
    to_try=[]
    audited=[]
    with prior.gpu_lease(plan["gpu"]) as device:
        torch.set_float32_matmul_precision("highest")
        for role in plan["teacher_order"]:
            model,tok=driver.source.open_role(original,role,device)
            child=Tokenizer.from_file(str(Path(config["model"]["path"])/"tokenizer.json"))
            completed=set(p["id"] for p in to_try)
            for item in plan["anchors"]:
                if item["id"] in completed:
                    continue
                lane=item["shape4_lane"]
                group=item["shape4_group"]
                anchors=dict(enumerate(item["anchors"]))
                if any(tok.decode(q["input_ids"]+anchors[i],skip_special_tokens=False)!=child.decode(
                       q["input_ids"]+anchors[i],skip_special_tokens=False) for i,q in enumerate(group)):
                    raise ValueError("The genuine early code history changes teacher token semantics")
                rows,_=driver.generate(model,tok,config,group,anchors=anchors,scored=[lane])
                target=rows[lane]
                words=driver.words(target)
                aligned=tok.decode(words,skip_special_tokens=False)==child.decode(words,skip_special_tokens=False)
                record={"id":item["id"],"kind":item["kind"],"teacher":role,"strict":target["strict"],"shared":aligned,
                        "tokens":len(words)}
                audited.append(record)
                print("teacher exact early native",record,flush=True)
                if target["strict"] and aligned:
                    to_try.append(item|{"teacher":role,"donor":words})
            del model
            torch.cuda.empty_cache()
        if to_try:
            model,tok=prior.model({"models":{study.graft.ROLE:config["model"]}},study.graft.ROLE,device)
        native=study.saved(study.BASE)
        results=[]
        for item in to_try:
            candidate={}
            teacher_words=item["donor"]
            for shape in (4,1):
                natural=item["native"][str(shape)]
                words=driver.words(natural)
                step=next((i for i,(a,b) in enumerate(zip(words,teacher_words)) if a!=b),None)
                if step is None or step<len(item["shared_prefix"]) or teacher_words[step] in config["stops"]:
                    continue
                lane=item["shape4_lane"] if shape==4 else 0
                group=item["shape4_group"] if shape==4 else [item["shape4_group"][item["shape4_lane"]]]
                start=item["index"]-item["index"]%shape
                exact={"shape":shape,"lane":lane,"step":step,"correct":teacher_words[step],"native":words[step],
                       "group":group,"prefixes":[driver.words(row)[:step] for row in native[str(shape)][start:start+shape]]}
                candidate[str(shape)]=witness.exact_release(model,tok,config,exact)
                print("early teacher release",item["id"],shape,candidate[str(shape)],flush=True)
            strict=len(candidate)==2 and all(r.get("release",{}).get("strict") and
                                             r["release"]["actions"] for r in candidate.values())
            foil=len(candidate)==2 and all(r.get("foil",{}).get("actions") and
                                           not r["foil"]["strict"] for r in candidate.values())
            results.append({"id":item["id"],"pair":item["pair"],"mode":"reentry","states":candidate,"teachers":{},
                            "donor_model":item["teacher"],"donor_anchor":item["kind"],"dual_strict":strict,
                            "negative_control":foil})
    study.store(RESULT,{"teacher_runs":audited,"rows":results,"certified":[x["id"] for x in results
                if x["dual_strict"] and x["negative_control"]]},(LOCK,Path(__file__)))
    return study.saved(RESULT)


if __name__=="__main__":
    run()
