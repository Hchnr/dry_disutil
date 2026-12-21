"""Transfer independently verified teacher computation states at nonfinal checkpoints."""

import argparse
from collections import Counter
from copy import deepcopy
from pathlib import Path
import re
from time import monotonic

import torch

from scripts import audit_olmo3_verified_arithmetic_state_branch as previous
from scripts.ifeval_run import sha, verify, write_json


NATIVE = previous.native
REPORT = NATIVE.REPORT / "sequential_verified_state"
WORK = NATIVE.WORK / REPORT.name
LOCK, OUT = REPORT / "protocol.json", REPORT / "paired.json"
BUDGET, MAX_CASES = 96, 4
ORIGINAL = ("computation-development-threshold-03", 4)


def numeric(tok,value):
    ids=tok.encode(str(value),add_special_tokens=False).ids
    return ids[0] if len(ids)==1 and tok.decode(ids,skip_special_tokens=False)==str(value) else None


def waypoint(tok,q,stage):
    gold=q["checkpoints"][stage-1]
    input_token=numeric(tok,gold)
    if input_token is None:
        return None
    current=q["checkpoints"][stage-2]
    p,k=q["rows"][stage-1]
    if q["family"]=="threshold":
        displaced=current+p if current>p else current-k
    elif q["family"]=="integer_order":
        displaced=current+p*k//2
    else:
        displaced=current+p-k
    foil=[]
    for wrong in dict.fromkeys((displaced,gold+1,gold-1,gold+2,gold-2)):
        token=numeric(tok,wrong)
        if wrong!=gold and token is not None:
            foil.append({"value":wrong,"token":token})
    return {"stage":stage,"gold":gold,"token":input_token,"foils":foil}


def freeze():
    earlier=NATIVE.freeze()
    if LOCK.exists():
        data=NATIVE.old.READ(LOCK)
        for path,digest in data["pins"].items():
            verify(Path(path),digest)
        return data
    prior=previous.freeze()
    recipient,source=(earlier[key] for key in ("student","teacher"))
    vocab_paths=[Path(spec["path"])/"tokenizer.json" for spec in (recipient,source)]
    rt,tt=(NATIVE.old.Tokenizer.from_file(str(p)) for p in vocab_paths)
    geometry=[]
    for q in earlier["cases"]:
        for j in range(2,len(q["checkpoints"])):
            target=waypoint(rt,q,j)
            if target is None:
                continue
            extension="\n".join(f"S{i}: {value}" for i,value in enumerate(q["checkpoints"][:j-1],1))
            extension+=f"\nS{j}: "
            prompt=q["question"]+extension
            tokens=rt.encode(prompt,add_special_tokens=False).ids
            critical=[target["token"]]+[p["token"] for p in target["foils"]]
            if tokens!=tt.encode(prompt,add_special_tokens=False).ids or any(
                    rt.id_to_token(i)!=tt.id_to_token(i) for i in tokens+critical):
                raise ValueError("Shared arithmetic state uses different role token meanings")
            geometry.append({**q,"input_ids":tokens,"provided_checkpoints":j-1,"target":target})
    originals=(NATIVE.LOCK,previous.LOCK,previous.OUT,*vocab_paths,Path(__file__),Path(NATIVE.__file__))
    plan={"pins":{str(p):sha(p) for p in originals},"gpu":2,"budget":BUDGET,"stops":prior["stops"],
          "student":recipient,"teacher":source,"anchors":geometry,"max_cases":MAX_CASES,
          "max_gap":earlier["max_recipient_action_gap"],"fixed_independent_opened":False,
          "scope":"Same revealed exact arithmetic programs, every tokenizable nonfinal S2 through S(n−1). "
                  "Common prompt prefills only earlier values independently verified by two oracles. "
                  "Qualify only where receiver top1 is a wrong numeric whole token, Math3.1 top1 and "
                  "teacher body through student head agree on the exact gold, receiver gap <=8, and an "
                  "independently meaningful wrong foil has equal one-token dose and gap <=8. Test at most "
                  "one anchor per case, at most four cases in the fixed expected-stage then case-ID order. "
                  "Do not reuse the previously completed threshold-03 S4 anchor as a first intervention. "
                  "Exact bounded native double A/A before any first action. Take a second action only "
                  "if the first teacher branch freely emits the next named, incorrect nonfinal checkpoint, "
                  "the next teacher action passes the same gate on identical live history, and at least "
                  "one further checkpoint remains to test without forcing. The dose-two foil has the "
                  "same first action and identical second prefix; it changes only the second digit. Compare "
                  "first-only as well and score unforced downstream state and final answer/EOS."}
    REPORT.mkdir(parents=True,exist_ok=True)
    WORK.mkdir(parents=True,exist_ok=True,mode=0o700)
    write_json(LOCK,plan)
    print("sequential arithmetic grid frozen",len(geometry),sha(LOCK),flush=True)
    return plan


def compare_heads(recv,donor,student,teacher,sout,tout,rt,way,max_gap):
    svec=sout.logits[0,-1].float()
    incumbent=int(svec.argmax())
    target=way["token"]
    valid_foils=[v for v in way["foils"] if v["token"]!=incumbent and
                 float(svec[incumbent]-svec[v["token"]])<=max_gap]
    foil=max(valid_foils,key=lambda v:float(svec[v["token"]]),default=None)
    views={
        "student_student":sout.logits,
        "teacher_teacher":tout.logits,
        "teacher_student":torch.nn.functional.linear(donor.hidden,student.lm_head.weight,student.lm_head.bias),
        "student_teacher":torch.nn.functional.linear(recv.hidden,teacher.lm_head.weight,teacher.lm_head.bias),
    }
    foil_id=incumbent if foil is None else foil["token"]
    margins={name:NATIVE.ranking(logits,target,incumbent,foil_id) for name,logits in views.items()}
    native_text=rt.decode([incumbent],skip_special_tokens=False)
    if incumbent==target:
        status="student_already_exact"
    elif (margins["teacher_teacher"]["top1"]!=target or margins["teacher_student"]["top1"]!=target):
        status="teacher_route_not_exact"
    elif NATIVE.TRIAL.MATH.rational(native_text) is None:
        status="student_not_numeric"
    elif foil is None or margins["student_student"]["target_minus_top"] < -max_gap:
        status="action_or_foil_not_competitive"
    else:
        status="eligible"
    return {"status":status,"student_token":incumbent,"student_surface":native_text,
            "target":target,"foil":foil,"full_vocab":margins}


def forward_on_history(step,q,history,state=None,require_native=None):
    saved = step(q["input_ids"]) if state is None else state
    cache=deepcopy(saved.past_key_values)
    for index,token in enumerate(history):
        if require_native is not None and index>=require_native and int(saved.logits[0,-1].argmax())!=token:
            return None
        saved=step([token],cache)
        cache=saved.past_key_values
    return saved


def second_waypoint(tok,q,first):
    stage=q["target"]["stage"]+1
    if stage>=len(q["checkpoints"]):
        return None,"no_remaining_independent_checkpoint"
    target=waypoint(tok,q,stage)
    if target is None:
        return None,"second_value_not_one_token"
    text, marks=NATIVE.score_checkpoints(tok,q,first["tokens"])
    found=marks.get(stage)
    if found is None:
        return None,"missing_native_second_checkpoint"
    if found["value"]==target["gold"]:
        return None,"free_second_checkpoint_already_correct"
    actual=numeric(tok,found["value"])
    if actual is None:
        return None,"free_second_value_not_one_token"
    left,right=found["span"]
    offsets={len(tok.decode(first["tokens"][:n],skip_special_tokens=False)):n for n in range(len(first["tokens"])+1)}
    start,end=offsets.get(left),offsets.get(right)
    if start is None or end is None or end!=start+1 or first["tokens"][start]!=actual:
        return None,"unaligned_second_token"
    if re.search(r"(?i)(?:answer\s*:|the final answer is|\\boxed\{)",text[:left]):
        return None,"second_checkpoint_after_answer"
    return (target,start,actual),"ready"


def brief(tok,q,result,start_stage):
    text,steps=NATIVE.score_checkpoints(tok,q,result["tokens"])
    final=NATIVE.TRIAL.MATH.final_rational(text)
    freely_scored=[{"stage":stage,"emitted":steps.get(stage,{}).get("value"),"expected":q["checkpoints"][stage-1]}
                   for stage in range(start_stage+1,len(q["checkpoints"])+1)]
    return {"final":None if final is None else str(final),"terminal":result["terminal"],
            "strict":result["terminal"] is not None and final is not None and str(final)==q["gold"]
                     and all(x["emitted"]==x["expected"] for x in freely_scored),
            "free_stages":freely_scored,"tokens":len(NATIVE.old.all_tokens(result))}


def follow(plan,q,recv,donor,student,teacher,rt,tt,screen):
    runtime={"cap":plan["budget"],"stops":plan["stops"]}
    state=recv(q["input_ids"])
    donor_state=donor(q["input_ids"])
    current=compare_heads(recv,donor,student,teacher,state,donor_state,rt,q["target"],plan["max_gap"])
    row={"id":q["id"],"stage":q["target"]["stage"],"family":q["family"],"screen":screen,"reloaded":current,"arms":{}}
    if current!=screen:
        # Logit ties may move slightly across separate cached allocator layouts.
        if (current["status"],current["student_token"],current["target"],current["foil"])!=(
                screen["status"],screen["student_token"],screen["target"],screen["foil"]):
            return row|{"status":"prefill_action_changed"}
    zero=NATIVE.from_state(recv,rt,q,runtime,state,[])
    replay=NATIVE.from_state(recv,rt,q,runtime,state,[])
    row["arms"].update(native=zero,native_replay=replay)
    if NATIVE.old.all_tokens(zero)!=NATIVE.old.all_tokens(replay):
        return row|{"status":"native_aa_mismatch"}
    chosen=current["target"]
    foil=current["foil"]["token"]
    teacher_result=NATIVE.from_state(recv,rt,q,runtime,state,[],chosen)
    row["arms"].update(teacher_first=teacher_result,foil_first=NATIVE.from_state(recv,rt,q,runtime,state,[],foil))
    second,reason=second_waypoint(rt,q,teacher_result)
    row["second_status"]=reason
    if second is None:
        return row|{"status":"single_compared"}
    next_way,next_at,native_next=second
    history=teacher_result["tokens"][:next_at]
    if any(rt.id_to_token(t)!=tt.id_to_token(t) for t in history):
        return row|{"status":"single_compared","second_status":"role_dependent_live_history"}
    # The only previous nonnative action in this history is the first chosen integer.
    second_student=forward_on_history(recv,q,history,state,require_native=1)
    if second_student is None or int(second_student.logits[0,-1].argmax())!=native_next:
        return row|{"status":"single_compared","second_status":"first_arm_history_not_reproducible"}
    second_donor=forward_on_history(donor,q,history,donor_state)
    assessed=compare_heads(recv,donor,student,teacher,second_student,second_donor,rt,next_way,plan["max_gap"])
    row["second_measurement"]=assessed|{"offset":next_at,"stage":next_way["stage"]}
    if assessed["status"]!="eligible":
        return row|{"status":"single_compared","second_status":assessed["status"]}
    check=NATIVE.from_state(recv,rt,q,runtime,second_student,history)
    row["arms"]["second_native_replay"]=check
    if NATIVE.old.all_tokens(check)!=NATIVE.old.all_tokens(teacher_result):
        return row|{"status":"single_compared","second_status":"second_cache_aa_mismatch"}
    row["arms"].update(teacher_twice=NATIVE.from_state(recv,rt,q,runtime,second_student,history,assessed["target"]),
                       teacher_then_foil=NATIVE.from_state(recv,rt,q,runtime,second_student,history,assessed["foil"]["token"]))
    return row|{"status":"sequential_compared","second_status":"compared"}


@torch.inference_mode()
def run(plan):
    if OUT.exists():
        verify(LOCK,NATIVE.old.READ(OUT)["protocol_sha256"])
        return
    started=monotonic()
    anchors=sorted(plan["anchors"],key=lambda q:(q["target"]["stage"],q["id"]))
    readings, trials=[],[]
    with NATIVE.GRAFT.prior.gpu_lease(plan["gpu"]) as device:
        student,rt=NATIVE.GRAFT.prior.model({"models":{"student":plan["student"]}},"student",device)
        teacher,tt=NATIVE.TRIAL.PANEL.open_role({"models":{"math31":plan["teacher"]}},"math31",device)
        with NATIVE.PROOF.action.steppable(student) as recv,NATIVE.PROOF.action.steppable(teacher) as donor:
            selected=set()
            targets=[]
            for q in anchors:
                s,t=recv(q["input_ids"]),donor(q["input_ids"])
                sc=compare_heads(recv,donor,student,teacher,s,t,rt,q["target"],plan["max_gap"])
                key=q["id"],q["target"]["stage"]
                readings.append({"id":q["id"],"stage":key[1],"family":q["family"],"target_value":q["target"]["gold"],**sc})
                if sc["status"]=="eligible" and key!=ORIGINAL and q["id"] not in selected:
                    selected.add(q["id"])
                    targets.append((q,sc))
            write_json(WORK/"screen.json",{"protocol_sha256":sha(LOCK),"rows":readings})
            print("screen",Counter(x["status"] for x in readings),
                  [(q["id"],q["target"]["stage"]) for q,_ in targets],round(monotonic()-started,1),flush=True)
            for q,sc in targets[:plan["max_cases"]]:
                result=follow(plan,q,recv,donor,student,teacher,rt,tt,sc)
                trials.append(result)
                write_json(WORK/"interventions_partial.json",{"protocol_sha256":sha(LOCK),"rows":trials})
                print(q["id"],result["status"],result.get("second_status"),{
                    k:brief(rt,q,r,q["target"]["stage"]+int(k in ("teacher_twice","teacher_then_foil","second_native_replay")))
                    for k,r in result["arms"].items()
                },round(monotonic()-started,1),flush=True)
    raw=WORK/"interventions.json"
    write_json(raw,{"protocol_sha256":sha(LOCK),"rows":trials})
    cases={(q["id"],q["target"]["stage"]):q for q in anchors}
    summaries=[]
    for r in trials:
        q=cases[r["id"],r["stage"]]
        summaries.append(r|{"arms":{
            k:brief(rt,q,raw_score,r["stage"]+int(k in ("teacher_twice","teacher_then_foil","second_native_replay")))
            for k,raw_score in r["arms"].items()}})
    write_json(OUT,{"protocol_sha256":sha(LOCK),"screen_sha256":sha(WORK/"screen.json"),
                    "raw_receipt_sha256":sha(raw),"counts":Counter(x["status"] for x in readings),
                    "eligible_in_case_order":[{"id":q["id"],"stage":q["target"]["stage"]} for q,_ in targets],
                    "interventions":summaries,"fixed_independent_opened":False})
    print("sealed",sha(OUT),Counter(r["status"] for r in trials),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("freeze","run"))
    a=p.parse_args()
    plan=freeze()
    if a.stage=="run":
        run(plan)
