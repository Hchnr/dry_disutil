"""Certify native reentry control-flow actions and counterfactual teacher preference."""

import ast
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from tokenizers import Tokenizer
import torch

from scripts import audit_olmo3_conditional_body_transport as geometry
from scripts import audit_olmo3_orientation_failure_semantics as semantic
from scripts import eval_olmo3_presence_late_teacher as foil_control
from scripts import eval_olmo3_reentry_control as study
from scripts.ifeval_run import sha, write_json


prior,driver=study.prior,study.driver
LOCK,RESULT=(study.REPORT/f"{name}.json" for name in ("fork_protocol","native_forks"))
MAX_RANK,MAX_GAP=8,4.0


def patches(text,mode):
    segment=semantic.FENCE.search(text)
    if not segment:
        return
    body=segment.group(2)
    try:
        tree=ast.parse(body)
    except SyntaxError:
        return
    parents={child:parent for parent in ast.walk(tree) for child in ast.iter_child_nodes(parent)}
    offsets=[0]
    for line in body.splitlines(keepends=True):
        offsets.append(offsets[-1]+len(line.encode()))
    raw=body.encode()
    for node in sorted((n for n in ast.walk(tree) if isinstance(n,(ast.Break,ast.Return,ast.Continue))),
                       key=lambda x:(x.lineno,x.col_offset)):
        context=parents.get(node)
        belongs=False
        while context is not None:
            if isinstance(context,(ast.For,ast.While)):
                belongs=True
                break
            if isinstance(context,(ast.FunctionDef,ast.AsyncFunctionDef)):
                break
            context=parents.get(context)
        if not belongs:
            continue
        if mode=="reentry" and isinstance(node,(ast.Break,ast.Return)):
            target=b"continue"
        elif mode=="halt" and isinstance(node,ast.Continue):
            target=b"break"
        else:
            continue
        a=offsets[node.lineno-1]+node.col_offset
        b=offsets[node.end_lineno-1]+node.end_col_offset
        result=(raw[:a]+target+raw[b:]).decode()
        yield type(node).__name__.casefold(),text[:segment.start(2)]+result+text[segment.end(2):]


def freeze():
    if LOCK.exists():
        return prior.pinned(LOCK)
    source=study.freeze()
    original=study.saved(study.BASE)
    rows=prior.READ(study.CAL)
    tokenizer=Tokenizer.from_file(str(Path(source["model"]["path"])/"tokenizer.json"))
    scorer=driver.scoring.source.panel.program_score
    selected,flanks=[],[]
    for i,case in enumerate(rows):
        if case["mode"]=="neutral":
            continue
        opposite=rows[i^1]
        if case["pair"]!=opposite["pair"] or case["mode"]==opposite["mode"]:
            raise ValueError("The exact opposite source specification was lost")
        pairs={}
        for shape in (4,1):
            records=original[str(shape)]
            record=records[i]
            if record["terminal"] not in source["stops"]:
                continue
            text=tokenizer.decode(record["tokens"],skip_special_tokens=False)
            if scorer(case,text)[0]!=record["strict"] or scorer(opposite,text)[0]==record["strict"]:
                continue
            actual_mode="reentry" if not record["strict"] else opposite["mode"]
            if case["mode"]=="halt" and not record["strict"]:
                actual_mode="halt"
            for kind,repaired in patches(text,actual_mode):
                if scorer(case,repaired)[0]==record["strict"] or scorer(opposite,repaired)[0]!=record["strict"]:
                    continue
                changed=semantic.retokenized_tail(tokenizer,record["tokens"],repaired)
                pivot=next((j for j,(a,b) in enumerate(zip(record["tokens"],changed)) if a!=b),None)
                if pivot is None:
                    continue
                native,action=record["tokens"][pivot],changed[pivot]
                spell=tokenizer.decode([native]).strip(),tokenizer.decode([action]).strip()
                if any(word not in {"break","continue","return"} for word in spell):
                    continue
                start=i-i%shape
                batch=rows[start:start+shape]
                prefixes=[driver.words(r)[:pivot] for r in records[start:start+shape]]
                lane=i-start
                fixed=action if not record["strict"] else native
                upset=native if not record["strict"] else action
                alt=list(batch)
                alt[lane]=opposite
                pairs[shape]={"shape":shape,"group":batch,"opposite":alt,"prefixes":prefixes,"lane":lane,
                              "step":pivot,"native":native,"correct":fixed,"wrong":upset,"raw":record,
                              "spell":spell,"own_strict":record["strict"],"mutation":kind}
                break
        if set(pairs)=={1,4} and all(r["own_strict"]==pairs[4]["own_strict"] for r in pairs.values()):
            row={"id":case["id"],"pair":case["pair"],"mode":case["mode"],"shapes":pairs}
            (flanks if pairs[4]["own_strict"] else selected).append(row)
    p={"pins":{str(path):sha(path) for path in (Path(__file__),Path(geometry.__file__),Path(semantic.__file__),
                                              study.LOCK,study.BASE)},"candidates":selected,"flanks":flanks,
       "gpu":3,"maximum_gap":MAX_GAP,"maximum_rank":MAX_RANK,
       "scope":"Only new training cases. Search exact existing loop-level break/return/continue alternatives "
               "that flip isolated semantics both ways between original and counterfactual programs. Measure actual "
               "student pre-fork BF16 and fully continue after one native close-ranked action in true B1/B4. "
               "Compare best same-dose alternate and matched native teacher only after one positive pupil. Teacher "
               "counterfactual changes the paired prompt but keeps identical executed student program tokens."}
    write_json(LOCK,p)
    print("frozen real code-native source forks",[(r["id"],[(s,d["step"],d["spell"]) for s,d in r["shapes"].items()])
                                                  for r in selected], "neutralized opposite flanks",
          [r["id"] for r in flanks],flush=True)
    return prior.pinned(LOCK)


def probes(net,tok,config,shape,p):
    own=geometry.capture(net,tok,config,p)
    return geometry.top(own.head,p["correct"])


def exact_release(net,tok,config,p):
    prefix=p["prefixes"][p["lane"]]
    desired=p["correct"]
    lane=p["lane"]
    current=probes(net,tok,config,p["shape"],p)
    result={"competition":current}
    if current["argmax"]!=p["native"] or current["rank"]>MAX_RANK or (
            -current["target_minus_winner"]>MAX_GAP or current["argmax"]==desired):
        return result
    plan=config|{"max_rank":MAX_RANK,"max_gap":MAX_GAP}
    generated,proc=driver.generate(net,tok,plan,p["group"],intervention=(lane,prefix,[desired],1),scored=[lane])
    good=generated[lane]
    result["release"]={"strict":good["strict"],"actions":proc.actions,"tokens":driver.words(good),"terminal":good["terminal"]}
    with patch.object(driver,"Continue",foil_control.Foil):
        generated,proc=driver.generate(net,tok,plan,p["group"],intervention=(lane,prefix,{p["step"]:desired},1),scored=[lane])
    alternative=generated[lane]
    result["foil"]={"strict":alternative["strict"],"actions":proc.actions,"tokens":driver.words(alternative),
                    "terminal":alternative["terminal"],"blocker":proc.blocker}
    return result


def exact_teacher(net,tok,pupil,config,p):
    for cases in (p["group"],p["opposite"]):
        for case,stem in zip(cases,p["prefixes"],strict=True):
            ids=case["input_ids"]+stem
            if tok.decode(ids,skip_special_tokens=False)!=pupil.decode(ids,skip_special_tokens=False):
                raise ValueError("A teacher comparison changes the recorded token semantics")
    own=geometry.capture(net,tok,config,p)
    opposite=geometry.capture(net,tok,config,p|{"group":p["opposite"]})
    a,b=p["correct"],p["wrong"]
    first=float(own.head[a]-own.head[b])
    second=float(opposite.head[a]-opposite.head[b])
    return {"own_correct":geometry.top(own.head,a),"inverse_correct":geometry.top(opposite.head,b),
            "own_margin":first,"inverse_margin":second,"semantic_difference":first-second}


@torch.inference_mode()
def run():
    locked=freeze()
    source=study.freeze()
    if RESULT.exists():
        return study.saved(RESULT)
    measured={}
    if not locked["candidates"]:
        study.store(RESULT,{"cases":measured,"accepted_distinct_families":[]},(LOCK,Path(__file__)))
        return measured
    with prior.gpu_lease(locked["gpu"]) as device:
        torch.set_float32_matmul_precision("highest")
        pupil,tok=prior.model({"models":{study.graft.ROLE:source["model"]}},study.graft.ROLE,device)
        for item in locked["candidates"]:
            states={}
            for shape,p in item["shapes"].items():
                states[shape]=exact_release(pupil,tok,source,p)
                result=states[shape]
                print("native reentry",item["id"],shape,result["competition"],
                      {k:(v["strict"],len(v["tokens"]),len(v["actions"])) for k,v in result.items()
                       if k in ("release","foil")},flush=True)
            measured[item["id"]]={"pair":item["pair"],"mode":item["mode"],"states":states,"teachers":{}}
        del pupil
        official=prior.pinned(driver.source.LOCK)
        for arm in ("code31","think"):
            new=[row for row in locked["candidates"] if any(
                r.get("release",{}).get("strict") or -r["competition"]["target_minus_winner"]<=8.
                for r in measured[row["id"]]["states"].values())]
            if not new:
                break
            teacher,actual_tok=driver.source.open_role(official,arm,device)
            for item in new:
                result={}
                for shape,p in item["shapes"].items():
                    result[shape]=exact_teacher(teacher,actual_tok,tok,source,p)
                measured[item["id"]]["teachers"][arm]=result
                print("teacher counterfactual",item["id"],arm,result,flush=True)
            del teacher
            torch.cuda.empty_cache()
    acceptable=[]
    for record in measured.values():
        if not all(v.get("release",{}).get("strict") and len(v["release"]["actions"])==1
                   for v in record["states"].values()):
            continue
        negative=all(v.get("foil",{}).get("actions") and not v["foil"]["strict"] for v in record["states"].values())
        teacher=any(all(v["own_margin"]>0 and v["inverse_margin"]<0 for v in group.values())
                    for group in record["teachers"].values())
        if negative or teacher:
            acceptable.append(record["pair"])
    study.store(RESULT,{"cases":measured,"accepted_distinct_families":sorted(set(acceptable))},(LOCK,Path(__file__)))
    print("prospective calibration coverage",sorted(set(acceptable)),flush=True)
    return study.saved(RESULT)


if __name__=="__main__":
    run()
