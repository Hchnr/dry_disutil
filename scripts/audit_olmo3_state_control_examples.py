"""Read out matched-state teachers after one disclosed training demonstration per contract."""

from pathlib import Path
import re

from tokenizers import Tokenizer
import torch

from scripts import audit_olmo3_state_control_forks as native
from scripts.ifeval_run import sha, write_json


study,prior,driver=native.study,native.prior,native.driver
LOCK=study.receipt("demonstration_protocol")
DONOR=study.receipt("demonstration_donors")
OUT=study.receipt("demonstration_causal_source")


def extra_anchors(tok,q,a,b):
    options=native.earlier.loop_prefix(tok,q,a)
    if not options:
        return {}
    loop=options.get("loop_header")
    if loop:
        start=len(loop)
        for n in range(start+1,min(len(a),start+36)):
            decoded=tok.decode(a[start:n],skip_special_tokens=False)
            if re.search(r"\n[ \t]*$",decoded) and decoded.strip() and a[:n]==b[:n]:
                options["after_first_loop_statement"]=a[:n]
                break
    return {label:prefix for label,prefix in options.items() if a[:len(prefix)]==b[:len(prefix)]}


def freeze():
    if LOCK.exists():
        return prior.pinned(LOCK)
    grid=native.freeze()
    p=study.freeze()
    tok=Tokenizer.from_file(str(Path(p["model"]["path"])/"tokenizer.json"))
    baseline=study.saved(study.receipt("student"))
    rows=prior.READ(study.CAL)
    targets=[]
    for t in grid["targets"]:
        i=t["index"]
        item=rows[i]
        first=item["tests"][0]
        if first==rows[i^1]["tests"][0]:
            raise ValueError("The first explicit example must distinguish the two specifications")
        anchors=extra_anchors(tok,item,baseline["4"][i]["tokens"],baseline["1"][i]["tokens"])
        if "signature" in anchors:
            targets.append(t|{"anchors":anchors,"disclosed_source_example":first})
    deps=(Path(__file__),Path(native.__file__),native.LOCK,study.LOCK,study.receipt("student"))
    params={"pins":{str(x):sha(x) for x in deps},"targets":targets,"gpu":4,"teacher":"code31",
            "maximum_actions":2,"rank":8,"gap":4.,"policy":"One disambiguating first explicit assertion per own training "
                "contract is visible to the Code3.1 teacher only. Student prompt and actual B1/B4 histories unchanged. "
                "Teacher generates code from a shared signature, loop header, or first loop statement where defined. "
                "Own eight assertions and opposite contract must separate the actual full teacher continuation. "
                "No solution code or test-side inputs supplied. Same-dose competitor required in both native shapes."}
    write_json(LOCK,params)
    return params


def altered(tok,group,item):
    current=list(group)
    lane=item["index"]%4
    original=current[lane]
    q=original|{"question":original["question"]+" Example behavior: "+item["disclosed_source_example"].removeprefix("assert ")+"."}
    prompt=prior.OLD.prior.code_prompt(q)
    current[lane]=q|{"prompt":prompt,"input_ids":tok.encode(prompt,add_special_tokens=False).ids}
    return current


@torch.inference_mode()
def run():
    if OUT.exists():
        return study.saved(OUT)
    lock=freeze()
    p=study.freeze()|{"max_rank":lock["rank"],"max_gap":lock["gap"]}
    cases=prior.READ(study.CAL)
    baseline=study.saved(study.receipt("student"))
    donor_data=[]
    qualified={}
    outcomes=[]
    with prior.gpu_lease(lock["gpu"]) as device:
        torch.set_float32_matmul_precision("highest")
        if DONOR.exists():
            donor_data=study.saved(DONOR)
        else:
            teacher,tok=driver.source.open_role(prior.pinned(driver.source.LOCK),lock["teacher"],device)
            student_tok=Tokenizer.from_file(str(Path(p["model"]["path"])/"tokenizer.json"))
            for item in lock["targets"]:
                i=item["index"]
                lane=i%4
                start=i-lane
                group=altered(tok,cases[start:start+4],item)
                for label,stem in reversed(item["anchors"].items()):
                    stems={j:driver.words(v)[:len(stem)] for j,v in enumerate(baseline["4"][start:start+4])}
                    if any(tok.decode(v,skip_special_tokens=False)!=student_tok.decode(v,skip_special_tokens=False)
                           for v in stems.values()):
                        raise ValueError("Replay prefix spellings differ between Code and compact pupil")
                    scores,_=driver.generate(teacher,tok,p,group,anchors=stems,scored=[lane])
                    row=scores[lane]
                    words=driver.words(row)
                    aligned=tok.decode(words,skip_special_tokens=False)==student_tok.decode(words,skip_special_tokens=False)
                    correct=aligned and native.semantic(tok,cases,i,row)
                    donor_data.append({"id":item["id"],"family":item["family"],"index":i,"label":label,"strict":correct,
                                       "teacher_natural_eos":row["terminal"],"tokens":words})
                    print("example donor",i,label,correct,len(words),flush=True)
            study.store("demonstration_donors",donor_data,(LOCK,Path(__file__)))
            del teacher
            torch.cuda.empty_cache()
        if any(row["strict"] for row in donor_data):
            net,tok=prior.model({"models":{"pupil":p["model"]}},"pupil",device)
            for donor in donor_data:
                if not donor["strict"] or donor["id"] in qualified:
                    continue
                i=donor["index"]
                for budget in (1,lock["maximum_actions"]):
                    states={}
                    for s in (4,1):
                        out=native.release_for(net,tok,p,cases,baseline,i,s,donor["tokens"],budget)
                        if out:
                            states[str(s)]=out
                        if not out.get("release",{}).get("semantic_own_only") or not out.get("foil",{}).get("same_dose"):
                            break
                    result={"id":donor["id"],"family":donor["family"],"teacher":lock["teacher"],"anchor":donor["label"],
                            "budget":budget,"states":states,"qualified":native.accepted(states)}
                    outcomes.append(result)
                    print("example release",i,donor["label"],budget,{s:(r["release"]["actions"],r["release"]["blocker"],
                               r["release"]["strict"],r.get("foil",{}).get("strict")) for s,r in states.items()},flush=True)
                    if result["qualified"]:
                        qualified[donor["id"]]=result
                        break
    study.store("demonstration_causal_source",{"qualified":qualified,"trials":outcomes},(LOCK,DONOR,Path(__file__)))
    return study.saved(OUT)


if __name__=="__main__":
    run()
