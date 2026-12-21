"""Measure teacher semantic-prompt differences at executable native boundary forks."""

import ast
from pathlib import Path
import re
from unittest.mock import patch

from tokenizers import Tokenizer
import torch

from scripts import eval_olmo3_boundary_contrast as experiment
from scripts import eval_olmo3_presence_late_teacher as matched
from scripts import audit_olmo3_conditional_body_transport as geometry
from scripts import audit_olmo3_orientation_failure_semantics as oracle
from scripts.ifeval_run import sha


driver,prior = experiment.driver,experiment.prior
LOCK,OUT = (experiment.REPORT/f"{name}.json" for name in ("source_contrast_protocol","source_contrasts"))
OPP = {"<":"<=","<=":"<",">":">=",">=":">"}


def toggles(text):
    fence=oracle.FENCE.search(text)
    if not fence:
        return
    code=fence.group(2)
    try:
        tree=ast.parse(code)
    except SyntaxError:
        return
    buf=code.encode()
    offsets=[0]
    for line in code.splitlines(keepends=True):
        offsets.append(offsets[-1]+len(line.encode()))
    for node in ast.walk(tree):
        if not isinstance(node,ast.Compare) or len(node.comparators)!=1:
            continue
        if not any(isinstance(name,ast.Name) and name.id=="limit" for name in ast.walk(node)):
            continue
        left,right=node.left,node.comparators[0]
        a=offsets[left.end_lineno-1]+left.end_col_offset
        b=offsets[right.lineno-1]+right.col_offset
        op=re.fullmatch(rb"\s*(<=|>=|<|>)\s*",buf[a:b])
        if op:
            edited=(buf[:a+op.start(1)]+OPP[op[1].decode()].encode()+buf[a+op.end(1):]).decode()
            yield text[:fence.start(2)]+edited+text[fence.end(2):]


def freeze():
    if LOCK.exists():
        return prior.pinned(LOCK)
    model=experiment.freeze()
    raw=experiment.rows(experiment.BASE)
    cases=prior.READ(experiment.CAL)
    tok=Tokenizer.from_file(str(Path(model["model"]["path"])/"tokenizer.json"))
    score=driver.scoring.source.panel.program_score
    rows=[]
    for i,case in enumerate(cases):
        opposite=cases[i^1]
        if opposite["pair"]!=case["pair"] or opposite["side"]==case["side"]:
            raise ValueError("Source semantics are not paired adjacent")
        for shape in (4,1):
            native=raw[str(shape)][i]
            if native["terminal"] not in model["stops"]:
                continue
            text=tok.decode(native["tokens"],skip_special_tokens=False)
            own=score(case,text)[0]
            if own!=native["strict"] or score(opposite,text)[0]==own:
                continue
            for changed in toggles(text):
                if score(case,changed)[0]==own or score(opposite,changed)[0]!=own:
                    continue
                words=oracle.retokenized_tail(tok,native["tokens"],changed)
                position=next((j for j,(a,b) in enumerate(zip(native["tokens"],words)) if a!=b),None)
                if position is None:
                    continue
                before,after=native["tokens"][position],words[position]
                spell=tok.decode([before]).strip()
                if spell not in OPP or tok.decode([after]).strip()!=OPP[spell]:
                    continue
                start=i-i%shape
                group=cases[start:start+shape]
                profiles={}
                for version in ("inclusive","strict"):
                    prompts=list(group)
                    prompts[i-start]=case if case["side"]==version else opposite
                    profiles[version]={"shape":shape,"lane":i-start,"step":position,"group":prompts,
                                       "prefixes":[driver.words(r)[:position] for r in raw[str(shape)][start:start+shape]]}
                good,bad=(before,after) if own else (after,before)
                targets={case["side"]:good,opposite["side"]:bad}
                rows.append({"case":case["id"],"pair":case["pair"],"shape":shape,"position":position,
                             "native":before,"before":own,"native_side":case["side"],"targets":targets,
                             "profiles":profiles,"actual_original":native})
                break
    pins=(Path(__file__),Path(geometry.__file__),Path(oracle.__file__),experiment.LOCK,experiment.BASE)
    p={"pins":{str(path):sha(path) for path in pins},"source":rows,"gpu":3,"max_gap":3.0,"max_rank":8,
       "positive_contrast_floor":.25,
       "scope":"Select only a single relation-token alternative from a real native source program for which the suffix "
               "passes exactly the reciprocal arithmetic boundary specifications after a verified textual mutation. "
               "Replay same emitted history with Code3.1 and Think on the two specifications. Preserve all B4 sibling "
               "histories and native EOS. The teacher signal is a difference of paired relative logits, not a teacher "
               "replacement text or a fitted known target. Qualify a one-action native execution contrast on own-side "
               "failures only within rank-eight/three-logit bound. Do not generate on the prospective roster."}
    driver.write_json(LOCK,p)
    print("frozen exact arithmetic boundary candidates",[(r["case"],r["shape"],r["position"],r["before"],r["targets"])
                                                          for r in rows],flush=True)
    return p


def check_tokens(student,tok,profile):
    for case,stem in zip(profile["group"],profile["prefixes"],strict=True):
        ids=case["input_ids"]+stem
        if student.decode(ids,skip_special_tokens=False)!=tok.decode(ids,skip_special_tokens=False):
            raise ValueError("A source boundary prefix crosses the exact common token semantics")


@torch.inference_mode()
def run():
    locked=freeze()
    config=experiment.freeze()
    if OUT.exists():
        return experiment.rows(OUT)
    complete=[]
    if not locked["source"]:
        experiment.save(OUT,{"rows":complete},(LOCK,Path(__file__)))
        return
    source=driver.source
    official=prior.pinned(source.LOCK)
    with prior.gpu_lease(locked["gpu"]) as device:
        torch.set_float32_matmul_precision("highest")
        net,st=prior.model({"models":{driver.graft.ROLE:config["model"]}},driver.graft.ROLE,device)
        code,ct=source.open_role(official,"code31",device)
        think,tt=source.open_role(official,"think",device)
        for plan in locked["source"]:
            row={k:v for k,v in plan.items() if k!="profiles"}
            scores={}
            a,b=plan["targets"]["inclusive"],plan["targets"]["strict"]
            for name,model,tokenizer in (("student",net,st),("code31",code,ct),("think",think,tt)):
                values={}
                if tokenizer.id_to_token(a)!=st.id_to_token(a) or tokenizer.id_to_token(b)!=st.id_to_token(b):
                    raise ValueError("Operator action crosses a tokenizer alias")
                for version,profile in plan["profiles"].items():
                    check_tokens(st,tokenizer,profile)
                    state=geometry.capture(model,tokenizer,config,profile)
                    wanted=a if version=="inclusive" else b
                    values[version]={"gap_a_minus_b":float(state.head[a]-state.head[b]),
                                     "action":geometry.top(state.head,wanted)}
                scores[name]=values|{"teacher_semantic_difference":values["inclusive"]["gap_a_minus_b"]-
                                                                      values["strict"]["gap_a_minus_b"]}
            row["contrasts"]=scores
            profile=plan["profiles"][plan["native_side"]]
            own=scores["student"][plan["native_side"]]["action"]
            if (not plan["before"] and own["rank"]<=locked["max_rank"] and -own["target_minus_winner"]<=locked["max_gap"]
                    and own["argmax"]==plan["native"]):
                desired=plan["targets"][plan["native_side"]]
                lane=profile["lane"]
                stem=profile["prefixes"][lane]
                roll,proc=driver.generate(net,st,config|{"max_gap":3.,"max_rank":8},profile["group"],
                                          intervention=(lane,stem,[desired],1),scored=[lane])
                row["release"]={"strict":roll[lane]["strict"],"tokens":driver.words(roll[lane]),"actions":proc.actions}
                changed={plan["position"]:desired}
                with patch.object(driver,"Continue",matched.Foil):
                    baseline,control=driver.generate(net,st,config|{"max_gap":3.,"max_rank":8},profile["group"],
                                                      intervention=(lane,stem,changed,1),scored=[lane])
                row["foil"]={"strict":baseline[lane]["strict"],"tokens":driver.words(baseline[lane]),
                             "actions":control.actions,"blocked":control.blocker}
            complete.append(row)
            print(row["case"],row["shape"],row["before"],
                  {a:(b["teacher_semantic_difference"],b["inclusive"]["action"]["rank"],b["strict"]["action"]["rank"])
                   for a,b in scores.items()},row.get("release",{}).get("strict"),flush=True)
    experiment.save(OUT,{"rows":complete},(LOCK,Path(__file__)))
    return complete


if __name__=="__main__":
    run()
