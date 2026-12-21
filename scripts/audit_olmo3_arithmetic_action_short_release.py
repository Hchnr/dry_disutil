"""Run the one teacher-certified intermediate action with exact bounded replay."""

import argparse
from pathlib import Path
import re

import torch

from scripts import audit_olmo3_verified_arithmetic_state_branch as previous
from scripts.ifeval_run import sha, verify, write_json


SOURCE, NATIVE=previous,previous.native
REPORT=previous.REPORT/"short_causal_release"
WORK=previous.WORK/"short_causal_release"
LOCK,OUT=REPORT/"protocol.json",REPORT/"paired.json"
FINAL_WINDOW=64


def freeze():
    upstream=SOURCE.freeze()
    if LOCK.exists():
        plan=NATIVE.old.READ(LOCK)
        for p,h in plan["pins"].items():
            verify(Path(p),h)
        return plan
    results=NATIVE.old.READ(SOURCE.OUT)
    verify(SOURCE.LOCK,results["protocol_sha256"])
    full=SOURCE.WORK/"raw.json"
    verify(full,results["raw_sha256"])
    if any(r["status"]=="branched" for r in results["rows"]):
        raise ValueError("The short endpoint must be established before any forced result")
    rows=[r for r in results["rows"] if r["status"]=="native_aa_mismatch"]
    if len(rows)!=1:
        raise ValueError("Expected the sole valid source-stage candidate with only long-run A/A failure")
    witness=rows[0]
    q=next(r for r in upstream["cases"] if r["id"]==witness["id"])
    if witness["full_vocab"]["teacher_body_teacher_head"]["top1"]!=q["expected_token"]:
        raise ValueError("The prior role measurement did not witness the exact mathematical action")
    wrong=witness["full_vocab"]["student_body_student_head"]["top1"]
    previous_foil=next(
        item for item in q["arithmetic_foils"] if str(item["number"])==witness["foil_token"]
    )
    plan={**{k:upstream[k] for k in ("student","teacher","stops","gpu")},
          "pins":{str(p):sha(p) for p in (Path(__file__),SOURCE.LOCK,SOURCE.OUT,full)},
          "case":q,"cap":FINAL_WINDOW,"original_student_token":wrong,"foil":previous_foil,
          "authority":"Two executable arithmetic oracles agree on the earlier checkpoints, exact teacher action, "
                      "remaining checkpoint and final value. Teacher top1 and crossed readout verified again "
                      "after same frozen prompt. Require two independent 64-token cached native releases to agree "
                      "fully before applying one chosen nonfinal numerical token. Three completing paths use the "
                      "same prompt and total budget, and teacher/foil use the same dose. Strictness requires "
                      "a free downstream checkpoint, the right declared final value and actual EOS.",
          "independent_opened":False}
    REPORT.mkdir(parents=True,exist_ok=True)
    WORK.mkdir(parents=True,exist_ok=True,mode=0o700)
    write_json(LOCK,plan)
    print("short causal lock",sha(LOCK),q["id"],flush=True)
    return plan


def check(tok,q,arm):
    text=tok.decode(arm["tokens"],skip_special_tokens=False)
    checkpoint=q["expected_stage"]+1
    match=re.search(rf"(?im)^\s*S{checkpoint}\s*[:=]\s*(?P<n>[+-]?\d+)\b",text)
    actual=None if match is None else int(match["n"])
    final=NATIVE.TRIAL.MATH.final_rational(text)
    return {"terminal":arm["terminal"],"final":None if final is None else str(final),
            "last_checkpoint":actual,"last_checkpoint_expected":q["checkpoints"][checkpoint-1],
            "strict":arm["terminal"] is not None and final is not None and str(final)==q["gold"]
                      and actual==q["checkpoints"][checkpoint-1],
            "n":len(NATIVE.old.all_tokens(arm))}


@torch.inference_mode()
def run(plan):
    if OUT.exists():
        verify(LOCK,NATIVE.old.READ(OUT)["protocol_sha256"])
        return
    q=plan["case"]
    with NATIVE.GRAFT.prior.gpu_lease(plan["gpu"]) as device:
        student,tok=NATIVE.GRAFT.prior.model({"models":{"student":plan["student"]}},"student",device)
        teacher,_=NATIVE.TRIAL.PANEL.open_role({"models":{"math31":plan["teacher"]}},"math31",device)
        with NATIVE.PROOF.action.steppable(student) as recv,NATIVE.PROOF.action.steppable(teacher) as donor:
            state=recv(q["input_ids"])
            source=donor(q["input_ids"])
            token=q["expected_token"]
            foil=plan["foil"]["token"]
            wrong=plan["original_student_token"]
            crossing=torch.nn.functional.linear
            margins={
                "student_body_student_head":NATIVE.ranking(state.logits,token,wrong,foil),
                "teacher_body_teacher_head":NATIVE.ranking(source.logits,token,wrong,foil),
                "teacher_body_student_head":NATIVE.ranking(
                    crossing(donor.hidden,student.lm_head.weight,student.lm_head.bias),token,wrong,foil),
                "student_body_teacher_head":NATIVE.ranking(
                    crossing(recv.hidden,teacher.lm_head.weight,teacher.lm_head.bias),token,wrong,foil)}
            arms={}
            ss=margins["student_body_student_head"]
            tt=margins["teacher_body_teacher_head"]
            if ss["top1"]!=wrong or tt["top1"]!=token or ss["target_minus_top"]<-8 or ss["foil_minus_native"]<-8:
                disposition="state_not_reproduced"
            else:
                arms["native"]=NATIVE.from_state(recv,tok,q,plan,state,[])
                arms["native_replay"]=NATIVE.from_state(recv,tok,q,plan,state,[])
                if NATIVE.old.all_tokens(arms["native"])!=NATIVE.old.all_tokens(arms["native_replay"]):
                    disposition="short_native_aa_mismatch"
                else:
                    arms["teacher"]=NATIVE.from_state(recv,tok,q,plan,state,[],token)
                    arms["foil"]=NATIVE.from_state(recv,tok,q,plan,state,[],foil)
                    disposition="compared"
    raw=WORK/"raw.json"
    write_json(raw,{"protocol_sha256":sha(LOCK),"id":q["id"],"margins":margins,"arms":arms})
    outcome={k:check(tok,q,v) for k,v in arms.items()}
    win=disposition=="compared" and outcome["teacher"]["strict"] and not (
        outcome["foil"]["strict"] or outcome["native"]["strict"])
    verify(LOCK,NATIVE.old.READ(raw)["protocol_sha256"])
    write_json(OUT,{"protocol_sha256":sha(LOCK),"raw_sha256":sha(raw),"id":q["id"],"status":disposition,
                    "expected_stage_value":q["expected_scalar"],"expected_final":q["gold"],
                    "margins":margins,"arms":outcome,"teacher_only_strict":win,
                    "physical_gate":False,"independent_opened":False})
    print("short causal result",sha(OUT),disposition,outcome,win,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("freeze","run"))
    a=p.parse_args()
    plan=freeze()
    if a.stage=="run":
        run(plan)
