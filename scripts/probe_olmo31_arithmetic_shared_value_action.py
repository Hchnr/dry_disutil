"""Free continuation after a verified donor action with matched lexical and task controls."""

import argparse
import re
from dataclasses import dataclass, field
from pathlib import Path

from tokenizers import Tokenizer

from drydistill.olmo_prefix_splice import Splice
from scripts import audit_olmo31_arithmetic_shared_value_handoff as source
from scripts.ifeval_run import sha, verify, write_json

REPORT=source.REPORT/"decision"
WORK=source.WORK/"decision"
LOCK,SELECT,FOILS=REPORT/"protocol.json",WORK/"actions.json",REPORT/"foil.json"
READ=source.READ
NUMBER_WORDS=frozenset(("zero","one","two","three","four","five","six","seven","eight","nine","ten","eleven",
                        "twelve","thirteen","fourteen","fifteen","sixteen","seventeen","eighteen","nineteen",
                        "twenty","thirty","forty","fifty","sixty","seventy","eighty","ninety",
                        "hundred","thousand","million","billion"))


@dataclass
class DecisionSplice(Splice):
    scored_tokens: list[tuple[int,float]]=field(default_factory=list)

    def choice(self,winner,logits):
        if len(self.emitted)==len(self.common) and winner==self.native_first and tuple(self.emitted)==self.common:
            base=logits[winner].float()
            vectors=logits.float().topk(64)
            self.scored_tokens=list(zip(vectors.indices.tolist(),(vectors.values-base).tolist(),strict=True))
        return super().choice(winner,logits)


def category(tok,n,stops):
    text=tok.decode([n],skip_special_tokens=False)
    word=text.strip()
    if n in stops or not word or re.search(r"[\d<>]",word) or word.casefold() in NUMBER_WORDS:
        return None
    if word.isalpha():
        return ("word",text[:1].isspace())
    if re.fullmatch(r"[,.;!?:+*/=−–—-]+",word):
        return ("sign",text[:1].isspace())
    return None


def before_final(case,prefix,tok):
    text=tok.decode(prefix,skip_special_tokens=False)
    return source.handoff.grade(case,source.GROUP,text,"length")["explicit_answer"] is None


def freeze():
    p=source.freeze()
    if LOCK.exists():
        proof=READ(LOCK)
        verify(SELECT,proof["data_sha256"])
        for path,digest in proof["pins"].items():
            verify(path,digest)
        return p,READ(SELECT)
    cohort=source.match()
    donor=source.packet(source.CODE,"handoff",p,bound=source.MATCH)
    tok=Tokenizer.from_file(str(Path(p["models"][source.MATH]["path"])/"tokenizer.json"))
    outcome,actions={},{}
    for item in cohort:
        target=item["target"]
        key=target["case"]["id"]
        math=target["outcomes"][source.MATH]
        code=donor[key]
        start=len(target["state"][source.MATH]["tokens"])
        entry={"family":target["case"]["family"],"common":target["case"]["common"],"offset":None,
               "native_math_strict":math["strict"],"native_code_strict":target["outcomes"][source.CODE]["strict"],
               "handoff_code_strict":code["strict"],"after_handoff_raw":code["raw_correct"]}
        outcome[key]=entry
        if not code["strict"]:
            entry["decision_status"]="donor_handoff_failed"
            continue
        a,b=math["tokens"],code["tokens"]
        step=next((i for i in range(start,min(start+17,len(a),len(b))) if a[i]!=b[i]),None)
        if step is None:
            entry["decision_status"]="no_nearby_true_fork"
            continue
        cand=b[step]
        entry["offset"]=step-start
        if category(tok,cand,p["stops"]) is None or not before_final(target["case"],a[:step],tok):
            entry["decision_status"]="fork_not_lexical_before_answer"
            continue
        control=None
        peer=item["peer"]
        if peer is not None:
            at=len(peer["state"][source.MATH]["tokens"])+step-start
            tokens=peer["outcomes"][source.MATH]["tokens"]
            if at<len(tokens) and before_final(peer["case"],tokens[:at],tok):
                control={"row":peer["case"],"native_next":tokens[at],"prefix":tokens[:at],
                         "original_strict":peer["outcomes"][source.MATH]["strict"],
                         "actual_change":tokens[at]!=cand}
        actions[key]={"target":{"row":target["case"],"native_next":a[step],"prefix":a[:step]},
                      "negative":control,"donor_token":cand}
        entry["decision_status"]="eligible"
        entry["action"]=tok.decode([cand],skip_special_tokens=False)
    REPORT.mkdir(exist_ok=True,parents=True)
    WORK.mkdir(exist_ok=True,parents=True,mode=0o700)
    source.PRIVATE(SELECT,actions)
    pins=(Path(__file__),source.LOCK,source.MATCH,source.SELECTED,source.REPORT/f"{source.CODE}_handoff.json",
          source.REPORT/f"{source.MATH}_native.json")
    write_json(LOCK,{"pins":{str(f):sha(f) for f in pins},"data_sha256":sha(SELECT),"cases":outcome,
                     "scope":"Development-only after fixed true same-history donor continuation. Use first "
                             "such near divergence, no number/EOS, frozen one-token recipient and paired "
                             "same-value negative interventions, then a native plausibility matched foil."})
    print("verified useful donor completions",sum(q["handoff_code_strict"] for q in outcome.values()),
          "lexical eligible",len(actions),flush=True)
    return p,actions


def save(name,data):
    path=WORK/f"{name}.json"
    source.PRIVATE(path,data)
    write_json(REPORT/f"{name}.json",{"lock":sha(LOCK),"path":str(path),"sha256":sha(path)})
    return data


def read(name):
    r=READ(REPORT/f"{name}.json")
    verify(LOCK,r["lock"])
    verify(r["path"],r["sha256"])
    return READ(r["path"])


def apply(name,p,actions,device):
    if not actions:
        save(name,{})
        return
    original=READ(source.CASES)["dev"]
    model,tok=source.handoff.open_model(source.MATH,device,p)
    source.handoff.check_tokenizer(tok,original)
    static={q["row"]["id"]:q for q in actions}
    if len(static)!=len(actions):
        raise ValueError("Different paired actions selected for an already used question")
    result={}
    for k in range(0,len(original),p["batch"]):
        block=original[k:k+p["batch"]]
        active={q["id"]:static[q["id"]] for q in block if q["id"] in static}
        if not active:
            continue
        label=f"{name}_{k:02d}"
        if (REPORT/f"{label}.json").exists():
            out=read(label)
        else:
            specs={q["id"]:Splice() for q in block}
            for key,q in active.items():
                specs[key]=DecisionSplice(tuple(q["prefix"]),q["native_next"],(q["token"],))
            raw=source.handoff.generation(model,tok,source.GROUP,block,p,specs)
            out={key:raw[key]|{"native_options":specs[key].scored_tokens} for key in active}
            save(label,out)
        for key,q in active.items():
            row=out[key]
            prefix=q["prefix"]
            if (row["tokens"][:len(prefix)]!=prefix or row["applied"]!=[q["token"]]
                    or row["tokens"][len(prefix)]!=q["token"] or not row["native_options"]):
                raise ValueError(f"Native exact action guard failed {name}/{key}")
        result.update(out)
    save(name,result)


def donor_run(p,actions,device):
    a=[]
    for row in actions.values():
        for key in ("target","negative"):
            if row[key] is not None:
                a.append(row[key]|{"token":row["donor_token"]})
    apply("donor_replacements",p,a,device)


def foil_run(p,actions,device):
    tested=read("donor_replacements")
    tok=Tokenizer.from_file(str(Path(p["models"][source.MATH]["path"])/"tokenizer.json"))
    launch, foils=[],{}
    for ident,q in actions.items():
        donor=q["donor_token"]
        m=tested[ident]["native_margins"][0]
        compatible=[(abs(v-m),token,v) for token,v in tested[ident]["native_options"]
                    if token not in (donor,q["target"]["native_next"])
                    and category(tok,token,p["stops"])==category(tok,donor,p["stops"])]
        if compatible and (best:=min(compatible))[0]<=.75:
            gap,token,rival=best
            foils[ident]={"token":token,"foil_margin":rival,"donor_margin":m,"gap":gap}
            launch.append(q["target"]|{"token":token})
    proof={"lock":sha(LOCK),"donor_sha256":sha(REPORT/"donor_replacements.json"),"tokens":foils}
    if FOILS.exists():
        if READ(FOILS)!=proof:
            raise ValueError("Equal-dose foil selection changed")
    else:
        write_json(FOILS,proof)
    apply("foil_replacements",p,launch,device)


def report(actions):
    donor,foil=(read(arm) for arm in ("donor_replacements","foil_replacements"))
    controls=READ(FOILS)
    verify(LOCK,controls["lock"])
    verify(REPORT/"donor_replacements.json",controls["donor_sha256"])
    rows=READ(LOCK)["cases"]
    supported=[]
    for ident,a in actions.items():
        q=rows[ident]
        ds=donor[ident]
        ps=donor.get(a["negative"]["row"]["id"]) if a["negative"] else None
        fs=foil.get(ident)
        q.update(donor_action_strict=ds["strict"],donor_action_length=len(ds["tokens"]),
                 donor_margin=ds["native_margins"][0],donor_action_raw=ds["raw_correct"],
                 foil_quantified=controls["tokens"].get(ident),foil_action_strict=fs["strict"] if fs else None,
                 negative_id=a["negative"]["row"]["id"] if a["negative"] else None,
                 negative_actually_changes=a["negative"]["actual_change"] if a["negative"] else False,
                 negative_strict=ps["strict"] if ps else None)
        if q["donor_action_strict"] and q["foil_action_strict"] is False and q["negative_actually_changes"] and q["negative_strict"]:
            supported.append(ident)
    doc={"lock_sha256":sha(LOCK),"cohort_sha256":sha(source.MATCH),"rows":rows,
         "supported":supported,"physical_gate":len(supported)>=3 and len({rows[k]["family"] for k in supported})>=2}
    write_json(REPORT/"result.json",doc)
    print(doc,flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action",choices=("freeze","donor","foil","report"))
    cli.add_argument("--device",default="cuda:0")
    args=cli.parse_args()
    p,actions=freeze()
    if args.action=="donor":
        donor_run(p,actions,args.device)
    elif args.action=="foil":
        foil_run(p,actions,args.device)
    elif args.action=="report":
        report(actions)
