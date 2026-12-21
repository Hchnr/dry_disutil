"""Test verified semantic arithmetic errors on new Math3.1-exclusive training cases."""

import argparse
from collections import Counter
from pathlib import Path
import re
from time import monotonic

import torch

from scripts import audit_olmo31_fixed_fusion_native_arithmetic_branch as primary
from scripts.ifeval_run import sha,verify,write_json


STUDY,PILOT = primary.base,primary.PILOT
REPORT=STUDY.REPORT/"reviewed_native_actions"
WORK=STUDY.WORK/"reviewed_native_actions"
LOCK,OUT=REPORT/"protocol.json",REPORT/"paired.json"
RULES={
 669: {"pattern":r"(?i)(?:the new quantities are[ \t]*|deck cards[^\n]*=[ \t]*) (?P<v>12)(?![0-9])",
       "authority":"Increase 10 deck cards by two fifths, which gives 14.",
       "target":"14","foil":"13","later_numbers":[42,84]},
 5129: {"pattern":r"(?i)strawberries[^\n]*(?:=)[ \t]*\$?(?P<v>48)(?![0-9])",
        "authority":"Subtract two groups of 12 strawberries from 60, which gives 36.",
        "target":"36","foil":"42","later_numbers":[96]},
 468: {"pattern":r"(?i)\$?48[ \t]*\+[ \t]*\$?72[ \t]*\+[ \t]*\$?[ \t]*(?P<v>72)(?![0-9])",
       "authority":"The final subtotal must include five discounted jackets at 72 each, which contribute 360.",
       "target":"360","foil":"400","later_numbers":[480,24]},
 860: {"pattern":r"(?i)Greg(?:'s|’s)[ \t]+net change[ \t]*:[ \t]*(?P<v>[-−]32)(?![0-9])",
       "authority":"Greg receives 32 from Fred and pays Earl 40, so the first sign is positive.",
       "target":"+32","foil":"+40","later_numbers":[28]},
 5693: {"pattern":r"(?i)Thursday[ \t]*:[ \t]*(?P<v>6)(?=[ \t]*[-−][ \t]*4)",
        "authority":"Thursday is measured from Tuesday's 10 sweaters, not Wednesday's 6.",
        "target":"10","foil":"8","later_numbers":[6,34]},
}


def freeze():
    p=STUDY.freeze()
    if LOCK.exists():
        config=PILOT.READ(LOCK)
        for path,digest in config["pins"].items():
            verify(Path(path),digest)
        return config
    source={role:STUDY.raw_rows(role) for role in ("fixed_masked","math31")}
    available={}
    for q,before,teacher in zip(p["cases"],source["fixed_masked"],source["math31"],strict=True):
        index=q["author_row_index"]
        if index not in RULES:
            continue
        if q["id"]!=before["id"] or before["id"]!=teacher["id"] or before["strict"] or not teacher["strict"]:
            raise ValueError("The reviewed case did not have an authentic Math3.1-exclusive outcome")
        row=RULES[index].copy()
        # The first source keeps whitespace according to the real emitted token window.
        if index==669:
            row["pattern"]=row["pattern"].replace("*) (","*)(")
        available[index]={"case":q,"rule":row}
    if set(available)!=set(RULES):
        raise ValueError("Review case set changed")
    REPORT.mkdir(parents=True,exist_ok=True)
    WORK.mkdir(parents=True,exist_ok=True,mode=0o700)
    pins=(Path(__file__),STUDY.LOCK,STUDY.REPORT/"fixed_masked.json",STUDY.REPORT/"math31.json")
    plan={"pins":{str(p):sha(p) for p in pins},"cases":list(available.values()),"cap":p["cap"],"gpu":1,
          "stops":p["stops"],"native_aa_first":128,"independent_opened":False,
          "scope":"After the original training-only native role comparison, reviewed all five examples with "
                  "native strict Math3.1 and nonstrict fixed fusion. Fix exactly their mathematically verified "
                  "semantic error slots before any intervention. Repeat the natural fused behavior in B1, "
                  "require exact rendered token alignment with identical 1–3-token dose and regenerate from the "
                  "exact recipient cache. The true replacement is a nonfinal computational value; the corrupt "
                  "replacement is a plausible alternative with identical token count. Report same-history "
                  "Math3.1 body under student head top choice independently of the oracle repair. A complete "
                  "rescue needs native failure/replay and corrupt failure, final correct+natural EOS, and a "
                  "subsequent freely generated arithmetic witness. No previously opened test used in design."}
    write_json(LOCK,plan)
    print("reviewed native actions frozen",len(available),sha(LOCK),flush=True)
    return plan


def locate(tok,tokens,rule):
    text=tok.decode(tokens,skip_special_tokens=False)
    wanted=re.search(rule["pattern"],text)
    if wanted is None:
        return None
    left,right=wanted.span("v")
    positions=PILOT.text_offsets(tok,tokens)
    if right not in positions:
        return None
    for start in range(left,max(-1,left-2),-1):
        if start not in positions or text[start:left].strip():
            continue
        lo,hi=positions[start],positions[right]
        original=tokens[lo:hi]
        padding=text[start:left]
        replacement=[tok.encode(padding+rule[k],add_special_tokens=False).ids for k in ("target","foil")]
        if not 1<=len(original)<=3 or not all(len(v)==len(original) for v in replacement):
            continue
        if len({tuple(v) for v in [original,*replacement]})!=3:
            continue
        if not all(tok.decode(tokens[:lo]+v+tokens[hi:],skip_special_tokens=False)==text[:left]+rule[k]+text[right:]
                   for k,v in zip(("target","foil"),replacement,strict=True)):
            continue
        return {"offset":lo,"native":original,"teacher":replacement[0],"foil":replacement[1],
                "original_surface":wanted["v"],"target_surface":rule["target"],"foil_surface":rule["foil"]}
    return None


def donor_preference(teacher,student,q,prefix,move):
    source,_=primary.same_state_prefix(teacher,q,prefix,False)
    cross=torch.nn.functional.linear(teacher.hidden,student.lm_head.weight,student.lm_head.bias).reshape(-1).float()
    target=move["teacher"][0]
    native=move["native"][0]
    return {"teacher_top":int(source.logits.argmax()),"body_student_head_top":int(cross.argmax()),
            "target":target,"target_rank":int((cross>cross[target]).sum())+1,
            "target_minus_top":float(cross[target]-cross.max()),"target_minus_native":float(cross[target]-cross[native])}


@torch.inference_mode()
def run(plan):
    if OUT.exists():
        verify(LOCK,PILOT.READ(OUT)["protocol_sha256"])
        return
    models=STUDY.freeze()
    rows=[]
    started=monotonic()
    with STUDY.models.leases.gpu_lease(plan["gpu"]) as device:
        student,tok=STUDY.models.open_role(models,"fixed_masked",device)
        teacher,source_tok=STUDY.models.open_role(models,"math31",device)
        with primary.OLD.steppable(student) as step,primary.OLD.steppable(teacher) as donor:
            for item in plan["cases"]:
                q,rule=(item[k] for k in ("case","rule"))
                natural,_,_=primary.OLD.greedy_trace(step,tok,q,plan|{"selection":{"max_rank":2}})
                row={"id":q["id"],"baseline":natural,"authority":rule["authority"]}
                if natural["strict"]:
                    row["status"]="already_strict_in_b1"
                else:
                    move=locate(tok,natural["tokens"],rule)
                    if move is None:
                        row["status"]="reviewed_native_slot_absent"
                    else:
                        prefix=natural["tokens"][:move["offset"]]
                        row["move"]=move
                        state,where=primary.same_state_prefix(step,q,prefix,True)
                        if state is None:
                            row.update(status="b1_prefix_replay_mismatch",first_difference=where)
                        elif any(tok.id_to_token(i)!=source_tok.id_to_token(i) for i in prefix):
                            row["status"]="role_dependent_live_history_id"
                        else:
                            replay,_,_=PILOT.PROOF.branch_rollout(step,tok,q,plan,state,prefix,[])
                            window=move["offset"]+plan["native_aa_first"]
                            replay_exact=PILOT.all_tokens(replay)[:window]==PILOT.all_tokens(natural)[:window]
                            row["native_aa_128"]=replay_exact
                            row["native_replay"]=replay
                            if not replay_exact or replay["strict"]:
                                row["status"]="native_clone_control_failed"
                            else:
                                row["preference"]=donor_preference(donor,student,q,prefix,move)
                                arms={}
                                for arm in ("teacher","foil"):
                                    trace,_,_=PILOT.PROOF.branch_rollout(step,tok,q,plan,state,prefix,move[arm])
                                    start=move["offset"]+len(move[arm])
                                    own=tok.decode(trace["tokens"][start:],skip_special_tokens=False)
                                    seen=sorted({rule_num for rule_num in rule["later_numbers"] if re.search(
                                        rf"(?<![.\d]){rule_num}(?![.\d])",own)})
                                    math=list(PILOT.operations(own,require_true=True))
                                    supported=[primary.key(r) for r in math if int(str(r["c"])) in seen
                                               ] if all(re.fullmatch(r"-?[0-9]+",r["c"]) for r in math) else [
                                        primary.key(r) for r in math if str(r["c"]) in {str(x) for x in seen}]
                                    arms[arm]={"score":trace,"free_later_numbers_present":seen,
                                               "free_later_binary_equations_matching_verified_values":supported}
                                row["arms"]=arms
                                row["status"]="compared"
                rows.append(row)
                write_json(WORK/"partial.json",{"protocol_sha256":sha(LOCK),"rows":rows})
                print(q["id"],row["status"],row.get("move"),row.get("preference"),
                      {k:PILOT.brief(v["score"]) for k,v in row.get("arms",{}).items()},round(monotonic()-started,1),flush=True)
    raw=WORK/"raw.json"
    write_json(raw,{"protocol_sha256":sha(LOCK),"rows":rows})
    wins=[r["id"] for r in rows if r["status"]=="compared" and r["arms"]["teacher"]["score"]["strict"]
          and not r["arms"]["foil"]["score"]["strict"]]
    grounded=[r["id"] for r in rows if r["id"] in wins and r["preference"]["body_student_head_top"]==r["preference"]["target"]
              and r["arms"]["teacher"]["free_later_binary_equations_matching_verified_values"]]
    compact=[x|{"baseline":PILOT.brief(x["baseline"]),
                "native_replay":PILOT.brief(x["native_replay"]) if "native_replay" in x else None,
                "arms":{role:data|{"score":PILOT.brief(data["score"])} for role,data in x.get("arms",{}).items()}} for x in rows]
    write_json(OUT,{"protocol_sha256":sha(LOCK),"raw_sha256":sha(raw),"statuses":Counter(x["status"] for x in rows),
                    "strict_teacher_replacement_only":wins,"body_grounded_free_math_witnesses":grounded,
                    "rows":compact,"independent_opened":False})
    print("reviewed native actions sealed",sha(OUT),wins,grounded,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("freeze","run"))
    a=p.parse_args()
    plan=freeze()
    if a.stage=="run":
        run(plan)
