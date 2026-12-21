"""Finite equal-dose windows from both outcomes of a same-value query pair."""

import argparse
import re
from pathlib import Path

from tokenizers import Tokenizer

from scripts import audit_olmo31_arithmetic_candidate_state as states
from scripts import audit_olmo31_arithmetic_late_value_policy as study
from scripts.ifeval_run import sha, verify, write_json
from scripts.probe_olmo31_arithmetic_shared_value_action import NUMBER_WORDS

REPORT=study.REPORT/"decision_windows"
WORK=study.WORK/"decision_windows"
LOCK,ROWS=REPORT/"protocol.json",WORK/"pairs.json"
DOSES=(1,2,4,8)
SIDES=("positive","negative")
READ=study.READ


def safe(tok,tokens,stops):
    for n in tokens:
        text=tok.decode([n],skip_special_tokens=False)
        if n in stops or re.search(r"[\d<>]",text) or text.strip().casefold() in NUMBER_WORDS:
            return False
    return True


def records():
    p=study.freeze()
    if LOCK.exists():
        freeze=READ(LOCK)
        for f,d in freeze["pins"].items():
            verify(f,d)
        verify(ROWS,freeze["rows_sha256"])
        return p,READ(ROWS)
    formed=study.REPORT/"result.json"
    score=READ(formed)
    verify(study.LOCK,score["protocol_sha256"])
    observed={r:study.packet(r,"cross",p) for r in study.ROLES}
    math,code=(observed[r] for r in study.ROLES)
    lookup={row["id"]:row for row in score["results"]}
    tok=Tokenizer.from_file(str(Path(p["models"][study.MATH]["path"])/"tokenizer.json"))
    rows={}
    reasons={}
    for q in READ(study.CASES)["dev"]:
        label=q["id"]
        result=lookup[label]
        pos,neg=(q[k]["id"] for k in SIDES)
        if not result["positive_math_self_exact"] or result["native"][study.MATH]["positive"]["strict"]:
            reasons[label]="no_exact_failed_positive_self"
            continue
        if not code[pos]["strict"] or not code[neg]["strict"]:
            reasons[label]="no_successful_paired_donor"
            continue
        seqs={k:code[q[k]["id"]]["tokens"] for k in SIDES}
        start=len(q["prefix"])
        diff=next((i for i in range(start,min(len(seqs["positive"]),len(seqs["negative"]),start+17))
                   if seqs["positive"][i]!=seqs["negative"][i]),None)
        if diff is None:
            reasons[label]="no_nearby_paired_donor_fork"
            continue
        prefix=seqs["positive"][:diff]
        if any(len(math[i]["tokens"])<=diff or math[i]["tokens"][:diff]!=prefix for i in (pos,neg)):
            reasons[label]="no_matched_recipient_bridge"
            continue
        if math[pos]["tokens"][diff]==seqs["positive"][diff]:
            reasons[label]="positive_original_action_already_matches"
            continue
        text=tok.decode(prefix,skip_special_tokens=False)
        if any(study.handoff.grade(q[k],study.GROUP,text,"length")["explicit_answer"] is not None for k in SIDES):
            reasons[label]="final_answer_already_in_history"
            continue
        admissible={}
        for size in DOSES:
            segments={side:seq[diff:diff+size] for side,seq in seqs.items()}
            if all(len(tokens)==size and safe(tok,tokens,p["stops"]) for tokens in segments.values()):
                admissible[str(size)]=segments
        if not admissible:
            reasons[label]="no_nonnumeric_nonstop_matching_window"
            continue
        rows[label]={"family":q["family"],"prefix":prefix,"offset":diff-start,
                     "sides":{s:{"case":q[s],"native_next":math[q[s]["id"]]["tokens"][diff]} for s in SIDES},
                     "windows":admissible}
        reasons[label]="joined"
    REPORT.mkdir(exist_ok=True,parents=True)
    WORK.mkdir(exist_ok=True,parents=True,mode=0o700)
    study.PRIVATE(ROWS,rows)
    files=(Path(__file__),study.LOCK,formed,study.REPORT/"math31_cross.json",study.REPORT/"code_cross.json")
    write_json(LOCK,{"pins":{str(f):sha(f) for f in files},"rows_sha256":sha(ROWS),"reasons":reasons,"doses":DOSES,
                     "scope":"Only use a verified late matched true-vs-wrong-value pair if Code completes both "
                             "naturally and if both conditional Math traces preserve the common Code bridge. "
                             "Test two actual Code successor windows of equal length in both factual prompts. "
                             "No number/EOS injection. Use only development, do not touch confirmation.",
                     "promotion":"A common boundary, demonstrated strict success on both aligned arms, failure "
                                 "on cross-swapped arms, and near-matched first action likelihood within 0.75 "
                                 "logit on each original Math state. Need at least three independent cases "
                                 "across two families before any physical fit."})
    print("window candidate coverage",reasons,flush=True)
    return p,rows


def read(which,size):
    name=REPORT/f"{which}_{size}.json"
    proof=READ(name)
    verify(LOCK,proof["lock"])
    verify(proof["raw"],proof["sha256"])
    return READ(proof["raw"])


def write(which,size,value):
    path=WORK/f"{which}_{size}.json"
    study.PRIVATE(path,value)
    write_json(REPORT/f"{which}_{size}.json",{"lock":sha(LOCK),"sha256":sha(path),"raw":str(path)})


def run(which,device):
    p,rows=records()
    if not rows:
        for size in DOSES:
            write(which,size,{})
        return
    pairs=READ(study.CASES)["dev"]
    full=[r[s] for r in pairs for s in SIDES]
    model,tok=study.handoff.open_model(study.MATH,device,p)
    study.handoff.check_tokenizer(tok,full)
    for size in DOSES:
        dim=str(size)
        if (REPORT/f"{which}_{size}.json").exists():
            read(which,size)
            continue
        specs={q["id"]:states.Splice() for q in full}
        active={}
        for data in rows.values():
            if dim not in data["windows"]:
                continue
            window=data["windows"][dim]
            selected=tuple(window[which])
            diag={s:tokens[0] for s,tokens in window.items()}
            for s,q in data["sides"].items():
                ident=q["case"]["id"]
                specs[ident]=states.ObservedSplice(tuple(data["prefix"]),q["native_next"],selected,
                                                   diagnostic_tokens=diag)
                active[ident]=(data["prefix"],selected,s)
        results={}
        if active:
            raw=study.handoff.generation(model,tok,study.GROUP,full,p,specs)
            for key,(prefix,actions,side) in active.items():
                answer=raw[key]
                if answer["applied"]!=list(actions) or answer["tokens"][:len(prefix)]!=prefix:
                    raise ValueError("Exact paired natural history/action window changed")
                r=study.stats(answer)
                results[key]=r | {"side":side,"logit_slack":specs[key].observed_margins}
        write(which,size,results)


def summarize():
    _,rows=records()
    scored={d:{side:read(side,d) for side in SIDES} for d in DOSES}
    support={}
    for ident,e in rows.items():
        a,b=(e["sides"][k]["case"]["id"] for k in SIDES)
        for dose,arm in scored.items():
            pos,neg=(arm[k] for k in SIDES)
            if a not in pos:
                continue
            gaps={i:abs(pos[i]["logit_slack"]["positive"]-pos[i]["logit_slack"]["negative"]) for i in (a,b)}
            if pos[a]["strict"] and neg[b]["strict"] and not pos[b]["strict"] and not neg[a]["strict"] and max(gaps.values())<=.75:
                support[ident]={"dose":dose,"gaps":gaps,"family":e["family"]}
                break
    o={"lock_sha256":sha(LOCK),"summary":scored,"support":support,
       "physical_gate":len(support)>=3 and len({s["family"] for s in support.values()})>=2}
    write_json(REPORT/"result.json",o)
    print(o,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("freeze","positive","negative","report"))
    parser.add_argument("--device",default="cuda:0")
    args=parser.parse_args()
    if args.action=="freeze":
        records()
    elif args.action=="report":
        summarize()
    else:
        run(args.action,args.device)
