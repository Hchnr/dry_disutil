"""Identify strict executable teacher actions at distinct states of actual source programs."""

from collections import defaultdict
from pathlib import Path
from unittest.mock import patch

from tokenizers import Tokenizer
import torch

from scripts import audit_olmo3_reentry_early_teacher as earlier
from scripts import audit_olmo3_reentry_control_forks as single
from scripts import eval_olmo3_state_control as study
from scripts.ifeval_run import sha, write_json


prior,driver=study.prior,study.driver
LOCK=study.receipt("fork_protocol")
DONORS=study.receipt("matched_donors")
OUT=study.receipt("native_causal_source")
ROLES=("code31","think")


def freeze():
    if LOCK.exists():
        return prior.pinned(LOCK)
    plan=study.freeze()
    rows=prior.READ(study.CAL)
    old=study.saved(study.receipt("student"))
    tok=Tokenizer.from_file(str(Path(plan["model"]["path"])/"tokenizer.json"))
    targets=[]
    for i,q in enumerate(rows):
        if any(old[str(s)][i]["strict"] for s in (1,4)):
            continue
        prefix=earlier.loop_prefix(tok,q,old["4"][i]["tokens"])
        prefix={k:v for k,v in prefix.items() if old["1"][i]["tokens"][:len(v)]==v}
        targets.append({"index":i,"id":q["id"],"family":q["family"],"anchors":prefix})
    pins=(Path(__file__),Path(earlier.__file__),Path(single.__file__),study.LOCK,study.receipt("student"),
          *[study.receipt(r) for r in ROLES])
    result={"pins":{str(p):sha(p) for p in pins},"targets":targets,"ranks":8,"gap":4.,"max_actions":2,
            "teacher_anchors":["loop_header","signature"],"gpu":3,
            "scope":"Only same native prompt paths on eight new training program pairs. Certify semantic donor discrimination "
                    "by running its program against both reciprocal specs. Follow at most two genuine competitive teacher "
                    "actions, then free release. Compare equal one- or two-action dose at the same matched state, keeping "
                    "earlier action identical and choosing alternate on final forced position. Evaluate B1 and B4 separately. "
                    "No previously revealed blind trajectory, reference text, or new held results proposes weights."}
    write_json(LOCK,result)
    return result


def semantic(tok,rows,i,outcome):
    if not outcome["strict"]:
        return False
    text=tok.decode(outcome["tokens"],skip_special_tokens=False)
    score=driver.scoring.source.panel.program_score
    return score(rows[i],text)[0] and not score(rows[i^1],text)[0]


@torch.inference_mode()
def build_donors(lock,plan,rows,old,device):
    if DONORS.exists():
        return study.saved(DONORS)
    tok=Tokenizer.from_file(str(Path(plan["model"]["path"])/"tokenizer.json"))
    official=prior.pinned(driver.source.LOCK)
    accepted=defaultdict(list)
    all_runs=[]
    for role in ROLES:
        plain=study.saved(study.receipt(role))["4"]
        teacher,ttok=driver.source.open_role(official,role,device)
        for item in lock["targets"]:
            i=item["index"]
            j=i-i%4
            lane=i%4
            batch=rows[j:j+4]
            options={"unconditioned":plain[i]}
            for label in lock["teacher_anchors"]:
                prefix=item["anchors"].get(label)
                if not prefix:
                    continue
                heads={q:driver.words(r)[:len(prefix)] for q,r in enumerate(old["4"][j:j+4])}
                if any(ttok.decode(q["input_ids"]+heads[k],skip_special_tokens=False)!=tok.decode(
                        q["input_ids"]+heads[k],skip_special_tokens=False) for k,q in enumerate(batch)):
                    raise ValueError("Teacher and compact student do not share the historical code prefix")
                outputs,_=driver.generate(teacher,ttok,plan,batch,anchors=heads,scored=[lane])
                options[label]=outputs[lane]
            for label,r in options.items():
                words=driver.words(r)
                matched=ttok.decode(words,skip_special_tokens=False)==tok.decode(words,skip_special_tokens=False)
                valid=matched and semantic(tok,rows,i,r)
                stat={"id":item["id"],"teacher":role,"anchor":label,"student_student_independent_checks":valid,
                      "teacher_strict":r["strict"],"tokens":words}
                all_runs.append(stat)
                if valid and words not in [x["tokens"] for x in accepted[item["id"]]]:
                    accepted[item["id"]].append(stat)
            print("source teacher",role,item["id"], [(k,x["strict"]) for k,x in options.items()],
                  "candidate distinct receipts",len(accepted[item["id"]]),flush=True)
        del teacher
        torch.cuda.empty_cache()
    study.store("matched_donors",{"all":all_runs,"eligible":dict(accepted)},(LOCK,Path(__file__)))
    return study.saved(DONORS)


class LastActionFoil(driver.Continue):
    def __call__(self,input_ids,scores):
        lane,prefix,schedule,budget=self.receiver
        offset=input_ids.shape[-1]-self.width
        if self.released or offset not in schedule or len(self.actions)>=budget:
            return scores
        expected,wanted= schedule[offset]
        if input_ids[lane,self.width:].tolist()!=expected:
            self.released=True
            return scores
        row=scores[lane]
        native=int(row.argmax())
        if offset==max(schedule):
            allowed=row.clone()
            allowed[[native,wanted,*self.plan["stops"]]]=-torch.inf
            wanted=int(allowed.argmax())
        rank=1+int((row>row[wanted]).sum())+int((row[:wanted]==row[wanted]).sum())
        gap=float(row[native].float()-row[wanted].float())
        if wanted==native or rank>self.plan["max_rank"] or gap>self.plan["max_gap"]:
            self.released=True
            return scores
        self.actions.append({"offset":offset,"native":native,"target":wanted,"rank":rank,"gap":gap})
        edited=scores.clone()
        edited[lane].fill_(-torch.inf)
        edited[lane,wanted]=row[wanted]
        return edited


def release_for(net,tok,plan,rows,old,i,shape,tokens,actions):
    native=driver.words(old[str(shape)][i])
    onset=next((j for j,(a,b) in enumerate(zip(native,tokens)) if a!=b),None)
    if onset is None or tokens[onset] in plan["stops"]:
        return {}
    lane=i%shape
    start=i-lane
    group=rows[start:start+shape]
    edited,trace=driver.generate(net,tok,plan,group,intervention=(lane,native[:onset],tokens[onset:],actions),
                                scored=[lane])
    corrected=edited[lane]
    data={"release":{"actions":trace.actions,"blocker":trace.blocker,"tokens":driver.words(corrected),
                     "terminal":corrected["terminal"],"strict":corrected["strict"],
                     "semantic_own_only":semantic(tok,rows,i,corrected)}}
    if not trace.actions or not data["release"]["semantic_own_only"]:
        return data
    schedule={r["offset"]:(driver.words(corrected)[:r["offset"]],r["target"]) for r in trace.actions}
    with patch.object(driver,"Continue",LastActionFoil):
        alternate,control=driver.generate(net,tok,plan,group,intervention=(lane,native[:onset],schedule,len(schedule)),
                                          scored=[lane])
    foil=alternate[lane]
    data["foil"]={"actions":control.actions,"strict":foil["strict"],"tokens":driver.words(foil),
                  "terminal":foil["terminal"],"same_dose":len(control.actions)==len(trace.actions)}
    return data


def accepted(rows):
    if set(rows)!={"1","4"}:
        return False
    if any(not r["release"]["semantic_own_only"] or not r.get("foil",{}).get("same_dose") or r["foil"]["strict"]
           for r in rows.values()):
        return False
    return [[(s["native"],s["target"]) for s in rows[shape]["release"]["actions"]]
            for shape in ("1","4")][0]==[(s["native"],s["target"]) for s in rows["4"]["release"]["actions"]]


@torch.inference_mode()
def run(stage):
    lock=freeze()
    plan=study.freeze()|{"max_rank":lock["ranks"],"max_gap":lock["gap"]}
    if OUT.exists() and stage=="all":
        return study.saved(OUT)
    cases=prior.READ(study.CAL)
    old=study.saved(study.receipt("student"))
    with prior.gpu_lease(lock["gpu"]) as device:
        torch.set_float32_matmul_precision("highest")
        donors=build_donors(lock,plan,cases,old,device)["eligible"]
        if stage=="donors":
            return {k:len(v) for k,v in donors.items()}
        model,tok=prior.model({"models":{"pupil":plan["model"]}},"pupil",device)
        trials=[]
        qualified={}
        for item in lock["targets"]:
            key,i=item["id"],item["index"]
            for budget in (1,lock["max_actions"]):
                if key in qualified:
                    break
                for q in donors.get(key,[]):
                    results={}
                    for shape in (4,1):
                        out=release_for(model,tok,plan,cases,old,i,shape,q["tokens"],budget)
                        if out:
                            results[str(shape)]=out
                        if not out.get("release",{}).get("semantic_own_only") or not out.get("foil",{}).get("same_dose"):
                            break
                    result={"id":key,"family":item["family"],"teacher":q["teacher"],"anchor":q["anchor"],
                            "budget":budget,"states":results,"qualified":accepted(results)}
                    trials.append(result)
                    small={s:(r["release"]["strict"],r["release"]["actions"],r.get("foil",{}).get("strict"),
                              r["release"]["blocker"]) for s,r in results.items()}
                    print("causal state",key,q["teacher"],q["anchor"],budget,small,flush=True)
                    if result["qualified"]:
                        qualified[key]=result
                        break
    study.store("native_causal_source",{"qualified":qualified,"trials":trials},(LOCK,DONORS,Path(__file__)))
    return study.saved(OUT)


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("donors","all"))
    args=parser.parse_args()
    data=run(args.stage)
    print(list(data.get("qualified",data)),flush=True)
