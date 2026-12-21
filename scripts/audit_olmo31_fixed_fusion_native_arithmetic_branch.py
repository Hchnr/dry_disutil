"""Find training-only whole-solve witnesses at independently verified computation arcs."""

import argparse
from collections import Counter
from fractions import Fraction
from pathlib import Path
import re
from time import monotonic

import torch

from scripts import audit_olmo31_fixed_fusion_train_math as base
from scripts.ifeval_run import sha, verify, write_json


PILOT = base.prior
OLD = PILOT.PROOF.action
REPORT = base.REPORT / "native_arithmetic_branches"
WORK = base.WORK / "native_arithmetic_branches"
LOCK,OUT = REPORT/"protocol.json",REPORT/"paired.json"
MAX_CASES,MAX_OFFSET,REPLAY_WINDOW,MAX_GAP = 5,512,128,7.
ANSWER = re.compile(r"(?i)\b(?:final\s+)?answer\s*:|\\boxed\{|</think>")
CLEAN_CUT = re.compile(r"[\s.!,;\]\)$}\\]*\Z")


def canonical(a,op,b,c):
    a,b=(str(Fraction(x)) for x in (a,b))
    if op in ("+","*"):
        a,b=sorted((a,b))
    return a,op,b,str(Fraction(c))


def key(row):
    return canonical(*(row[x] for x in ("a","op","b","c")))


def freeze():
    source=base.freeze()
    if LOCK.exists():
        plan=PILOT.READ(LOCK)
        for p,d in plan["pins"].items():
            verify(Path(p),d)
        return plan
    REPORT.mkdir(parents=True,exist_ok=True)
    WORK.mkdir(parents=True,exist_ok=True,mode=0o700)
    plan={"pins":{str(p):sha(p) for p in (Path(__file__),base.LOCK,Path(base.__file__),
                                         Path(PILOT.__file__),Path(OLD.__file__),Path(PILOT.PROOF.__file__))},
          "gpu":2,"max_cases":MAX_CASES,"max_offset":MAX_OFFSET,"replay_window":REPLAY_WINDOW,
          "max_recipient_gap":MAX_GAP,"cap":source["cap"],"stops":source["stops"],"independent_opened":False,
          "scope":"Use new GSM8K author-training proofs and a teacher's native strict generation. Only consider "
                  "receiver-native failures, with a real solved source on the same original question. Prefer a "
                  "one-token numeric error in an independently verified intermediate arithmetic relation that "
                  "the donor uses downstream. Otherwise use the next donor intermediate equation that descends "
                  "from a recipient-verified native arithmetic prerequisite, absent from the receiver trace. "
                  "In this case compare no insertion, common correct operator/operand stem, and same stem plus "
                  "one correct or plausibly wrong integer token. Check teacher/body source and student full-vocab "
                  "top1 at the exact shared stem. Require explicit final exact answer and natural EOS plus "
                  "independent later equation, full receiver prefix preservation, 128-token native A/A equality, "
                  "and unchanged baseline strict failure. A prepended stem can identify mechanism but cannot "
                  "qualify a static fit without a native arithmetic-action witness."}
    write_json(LOCK,plan)
    print("causal protocol frozen",sha(LOCK),flush=True)
    return plan


def verified(tok,q,raw):
    result=list(PILOT.operations(tok.decode(raw["tokens"],skip_special_tokens=False),require_true=True))
    authority={canonical(*arc) for arc in q["verified_author_steps"]}
    return [arc for arc in result if key(arc) in authority]


def downstream(arc,after,gold):
    return arc["c"]!=gold and any(arc["c"] in (other["a"],other["b"]) and other["c"]!=gold for other in after)


def clean_bound(tok,tokens,text,end):
    for count in range(1,len(tokens)+1):
        prefix=tok.decode(tokens[:count],skip_special_tokens=False)
        if len(prefix)>=end:
            if prefix.startswith(text[:end]) and CLEAN_CUT.fullmatch(prefix[end:]):
                return count
            return None
    return None


def numeric(tok,scalar):
    if Fraction(scalar).denominator!=1:
        return None
    want=str(int(Fraction(scalar)))
    ids=tok.encode(want,add_special_tokens=False).ids
    if len(ids)==1 and tok.decode(ids,skip_special_tokens=False)==want:
        return ids[0]
    return None


def numeric_foil(tok,scalar,winner,excluded):
    value=int(Fraction(scalar))
    candidates=[(offset,numeric(tok,str(value+offset))) for offset in (1,-1,2,-2)]
    return [(value+i,k) for i,k in candidates if k is not None and k not in {winner,*excluded}]


def choose(tok,q,student,sources,plan):
    generated=student["tokens"]
    body=tok.decode(generated,skip_special_tokens=False)
    receiver=list(PILOT.operations(body,require_true=False))
    exact_receiver={key(arc) for arc in receiver if arc["exact"]}
    spans=PILOT.text_offsets(tok,generated)
    choices=[]
    for role,trace in sources.items():
        donor=verified(tok,q,trace)
        for n,arc in enumerate(donor):
            if not downstream(arc,donor[n+1:],q["gold"]):
                continue
            target=numeric(tok,arc["c"])
            if target is None:
                continue
            later=[key(x) for x in donor[n+1:] if arc["c"] in (x["a"],x["b"])]
            for ref in receiver:
                limit=ref["c_span"][1]
                if ANSWER.search(body[:limit]):
                    continue
                if not ref["exact"] and (arc["a"],arc["op"],arc["b"])==(ref["a"],ref["op"],ref["b"]):
                    window=PILOT.literal_window(tok,spans,generated,ref["c_span"])
                    if window is None:
                        continue
                    cut,orig=window
                    if len(orig)!=1 or not 0<cut<plan["max_offset"] or orig[0]==target:
                        continue
                    choices.append({"mode":"native_rhs","offset":cut,"stem":[],"teacher_role":role,
                                    "authority":key(arc),"later_authority":later,"target":target,
                                    "target_value":arc["c"],"forced_would_replace":orig[0]})
                elif (ref["exact"] and ref["c"] in (arc["a"],arc["b"])
                      and key(ref) in {key(r) for r in donor[:n]} and key(arc) not in exact_receiver):
                    cut=clean_bound(tok,generated,body,limit)
                    if cut is None or not 0<cut<plan["max_offset"]:
                        continue
                    if any(Fraction(arc[k]).denominator!=1 for k in ("a","b")):
                        continue
                    actual=f"\n\n{arc['a']} {arc['op']} {arc['b']} = "
                    stem=tok.encode(actual,add_special_tokens=False).ids
                    if len(stem)>12 or tok.decode(stem,skip_special_tokens=False)!=actual:
                        continue
                    choices.append({"mode":"missing_author_arc","offset":cut,"stem":stem,"teacher_role":role,
                                    "authority":key(arc),"later_authority":later,"target":target,
                                    "target_value":arc["c"],"forced_would_replace":None})
    return sorted(choices,key=lambda x:(x["mode"]!="native_rhs",x["offset"],x["teacher_role"],x["target"]))


def same_state_prefix(step,q,tokens,ensure_native):
    state=step(q["input_ids"])
    for i,value in enumerate(tokens):
        if ensure_native and int(state.logits[0,-1].argmax())!=value:
            return None,i
        state=step([value],state.past_key_values)
    return state,None


def append_stem(step,state,stem):
    for token in stem:
        state=step([token],state.past_key_values)
    return state


def resolve_math(q,tok,trace,option):
    text=tok.decode(trace["tokens"],skip_special_tokens=False)
    tokens_offset=option["offset"]+len(option["stem"])+1
    seen={key(x) for x in PILOT.operations(tok.decode(trace["tokens"][tokens_offset:],skip_special_tokens=False),
                                          require_true=True)}
    later=list(seen.intersection(tuple(x) for x in option["later_authority"]))
    return {"strict":trace["strict"],"free_later_equation":sorted(later),
            "scorer":PILOT.brief(trace),"raw_text_ended":text[-80:]}


def run(plan):
    if OUT.exists():
        verify(LOCK,PILOT.READ(OUT)["protocol_sha256"])
        return
    frozen=base.freeze()
    paired=PILOT.READ(base.OUT)
    verify(base.LOCK,paired["protocol_sha256"])
    matched={r:["unused"] for r in base.ROLES}
    for role in base.ROLES:
        matched[role]={r["id"]:r for r in base.raw_rows(role)}
    eligible=[]
    filtered=Counter()
    tok=base.Tokenizer.from_file(str(Path(frozen["models"]["fixed_masked"]["path"])/"tokenizer.json"))
    for q in frozen["cases"]:
        if matched["fixed_masked"][q["id"]]["strict"]:
            continue
        sources={r:matched[r][q["id"]] for r in ("math31","code31") if matched[r][q["id"]]["strict"]}
        if not sources:
            filtered["no_strict_native_source"]+=1
            continue
        arcs=choose(tok,q,matched["fixed_masked"][q["id"]],sources,plan)
        if not arcs or arcs[0]["mode"]!="native_rhs":
            filtered["no_direct_native_rhs_in_b6"]+=1
        if not arcs:
            filtered["no_matched_author_arc_in_b6"]+=1
        # Retest strictly donor-only eligible cases even if lexical geometry changes in B1.
        eligible.append((q,sources,arcs))
    eligible.sort(key=lambda item:(not item[2],item[2][0]["mode"]!="native_rhs" if item[2] else True,
                                   item[0]["id"]))
    started=monotonic()
    rows=[]
    if eligible:
        with base.models.leases.gpu_lease(plan["gpu"]) as device:
            student,tok=base.models.open_role(frozen,"fixed_masked",device)
            with OLD.steppable(student) as step:
                teachers={}
                for q,source,_ in eligible[:plan["max_cases"]]:
                    row={"id":q["id"],"source_roles":list(source)}
                    result,_,_=OLD.greedy_trace(step,tok,q,plan|{"selection":{"max_rank":4}})
                    row["baseline"]=result
                    if result["strict"]:
                        row["result"]="b1_already_strict"
                    else:
                        found=choose(tok,q,result,source,plan)
                        if not found:
                            row["result"]="no_matching_author_math_state"
                        else:
                            option=found[0]
                            row["option"]=option
                            prefix=result["tokens"][:option["offset"]]
                            current,error=same_state_prefix(step,q,prefix,True)
                            if current is None:
                                row.update(result="native_prefix_mismatch",first_difference=error)
                            else:
                                replay,_,_=PILOT.PROOF.branch_rollout(step,tok,q,plan,current,prefix,[])
                                row["native_replay"]=replay
                                left=PILOT.all_tokens(result)
                                right=PILOT.all_tokens(replay)
                                window=option["offset"]+plan["replay_window"]
                                if left[:window]!=right[:window] or replay["strict"]:
                                    row["result"]="native_replay_failed"
                                else:
                                    active=append_stem(step,current,option["stem"])
                                    role=option["teacher_role"]
                                    if role not in teachers:
                                        teachers[role]=base.models.open_role(frozen,role,device)[0]
                                    with OLD.steppable(teachers[role]) as donor:
                                        donor_state,_=same_state_prefix(donor,q,prefix+option["stem"],False)
                                        cross=torch.nn.functional.linear(donor.hidden,student.lm_head.weight,
                                                                         student.lm_head.bias).reshape(-1).float()
                                        a=active.logits[0,-1].float()
                                        t=option["target"]
                                        foils=numeric_foil(tok,option["target_value"],t,[int(a.argmax()),*plan["stops"]])
                                        foil=max(foils,key=lambda k:float(a[k[1]]),default=None)
                                        native_gap=float(a.max()-a[t])
                                        row["same_history_action"]={"student_top":int(a.argmax()),
                                                                    "student_rank":int((a>a[t]).sum())+1,
                                                                    "student_gap":native_gap,
                                                                    "teacher_top":int(donor_state.logits.argmax()),
                                                                    "teacher_body_student_head_top":int(cross.argmax()),
                                                                    "foil":foil}
                                        if foil is None or native_gap>plan["max_recipient_gap"] or int(cross.argmax())!=t:
                                            row["result"]="no_teacher_body_competitive_action"
                                        elif int(a.argmax())==t:
                                            row["result"]="recipient_already_selects_correct_at_stem"
                                        else:
                                            common=prefix+option["stem"]
                                            control,_,_=PILOT.PROOF.branch_rollout(step,tok,q,plan,active,common,[])
                                            teacher,_,_=PILOT.PROOF.branch_rollout(step,tok,q,plan,active,common,[t])
                                            other,_,_=PILOT.PROOF.branch_rollout(step,tok,q,plan,active,common,[foil[1]])
                                            row["arms"]={"stem_alone":control,"teacher":teacher,"foil":other}
                                            scored={k:resolve_math(q,tok,x,option) for k,x in row["arms"].items()}
                                            row["free_math_scores"]=scored
                                            row["result"]="compared"
                                            row["teacher_only"]=scored["teacher"]["strict"] and bool(
                                                scored["teacher"]["free_later_equation"]) and not (
                                                scored["foil"]["strict"] or scored["stem_alone"]["strict"])
                    rows.append(row)
                    write_json(WORK/"partial.json",{"protocol_sha256":sha(LOCK),"rows":rows})
                    print(q["id"],row["result"],row.get("same_history_action"),
                          row.get("free_math_scores"),round(monotonic()-started,1),flush=True)
    tape=WORK/"raw.json"
    write_json(tape,{"protocol_sha256":sha(LOCK),"rows":rows})
    strict=[r["id"] for r in rows if r.get("teacher_only")]
    static=[r["id"] for r in rows if r.get("teacher_only") and r["option"]["mode"]=="native_rhs"]
    write_json(OUT,{"protocol_sha256":sha(LOCK),"raw_sha256":sha(tape),"baseline_summary_sha256":sha(base.OUT),
                    "source_strict_native_failures":len(eligible),"b6_screen":filtered,
                    "b1_results":Counter(x["result"] for x in rows),"teacher_only_strict":strict,
                    "native_weight_candidate_witnesses":static,"independent_opened":False,
                    "rows":[x|{"baseline":PILOT.brief(x["baseline"]),
                               "native_replay":PILOT.brief(x["native_replay"]) if "native_replay" in x else None,
                               "arms":{k:PILOT.brief(y) for k,y in x.get("arms",{}).items()}} for x in rows]})
    print("causal evidence",sha(OUT),filtered,len(eligible),strict,static,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("freeze","run"))
    a=p.parse_args()
    config=freeze()
    if a.stage=="run":
        run(config)
