"""Test same-cache numeric actions after explicitly verified prior computations."""

import argparse
from collections import Counter
from pathlib import Path
from time import monotonic

import torch

from scripts import audit_olmo3_computation_state_teacher as native
from scripts.ifeval_run import sha, verify, write_json


REPORT = native.REPORT / "oracle_checkpoint_branch"
WORK = native.WORK / REPORT.name
LOCK = REPORT / "protocol.json"
OUT = REPORT / "paired.json"


def freeze():
    previous=native.freeze()
    if LOCK.exists():
        config=native.old.READ(LOCK)
        for p,h in config["pins"].items():
            verify(Path(p),h)
        return config
    receiver,teacher=(previous[r] for r in ("student","teacher"))
    tok,donor_tok=(native.old.Tokenizer.from_file(str(Path(r["path"])/"tokenizer.json")) for r in (receiver,teacher))
    cases=[]
    for case in previous["cases"]:
        index=len(case["checkpoints"])-1
        gold=case["checkpoints"][index-1]
        scalar=tok.encode(str(gold),add_special_tokens=False).ids
        if len(scalar)!=1 or tok.decode(scalar,skip_special_tokens=False)!=str(gold):
            continue
        prefix="\n".join(f"S{i}: {value}" for i,value in enumerate(case["checkpoints"][:index-1],1))
        prefix+=f"\nS{index}: "
        text=case["question"]+prefix
        ids=tok.encode(text,add_special_tokens=False).ids
        if ids!=donor_tok.encode(text,add_special_tokens=False).ids or any(
                tok.id_to_token(i)!=donor_tok.id_to_token(i) for i in ids+scalar):
            raise ValueError("Role tokenizations differ within the actual state")
        prior=case["checkpoints"][index-2]
        p,q=case["rows"][index-1]
        if case["family"]=="threshold":
            wrong=(prior+p if prior>p else prior-q)
        elif case["family"]=="integer_order":
            wrong=prior+p*q//2
        else:
            wrong=prior+p-q
        alternatives=[]
        for mistaken in dict.fromkeys((wrong,gold+1,gold-1,gold+2,gold-2)):
            encoded=tok.encode(str(mistaken),add_special_tokens=False).ids
            if mistaken!=gold and len(encoded)==1 and tok.decode(encoded,skip_special_tokens=False)==str(mistaken):
                alternatives.append({"number":mistaken,"token":encoded[0]})
        cases.append(case|{"original_input_ids":case["input_ids"],"input_ids":ids,"prompt_extension":prefix,
                           "expected_stage":index,"expected_scalar":gold,"expected_token":scalar[0],
                           "arithmetic_foils":alternatives})
    plan={**{k:previous[k] for k in ("student","teacher","stops","cap","gpu","max_recipient_action_gap")},
          "pins":{str(p):sha(p) for p in (Path(__file__),native.LOCK,Path(native.__file__),native.OUT)},
          "cases":cases,"max_branched":4,"independent_opened":False,
          "scope":"Fresh calibration prompts only, one fixed nonfinal penultimate checkpoint per original development "
                  "case with a one-token numeric value. Independent arithmetic oracle supplies earlier checkpoints "
                  "as common context. No teacher tokens are used in that prefilling. Same exact prefix for native "
                  "teacher and receiver and crossed readout. After the shared prefill, strict branches need teacher "
                  "top1 correct, a different actual recipient top1 numeric, a plausible same-dose numeric foil, "
                  "and recipient target and foil both within 8 logit of its own preferred token. Native cache A/A "
                  "must reproduce complete native release prior to assigning either single-token intervention. "
                  "Recipient emits whole downstream continuation including independent final arithmetic and EOS. "
                  "This diagnostic is not a physical writeback or a test of unprefilled native success."}
    REPORT.mkdir(parents=True,exist_ok=True)
    WORK.mkdir(parents=True,exist_ok=True,mode=0o700)
    write_json(LOCK,plan)
    print("verified prior states frozen",len(cases),sha(LOCK),flush=True)
    return plan


@torch.inference_mode()
def run(plan):
    if OUT.exists():
        verify(LOCK,native.old.READ(OUT)["protocol_sha256"])
        return
    started=monotonic()
    stats=Counter()
    out=[]
    with native.GRAFT.prior.gpu_lease(plan["gpu"]) as device:
        student,tok=native.GRAFT.prior.model({"models":{"student":plan["student"]}},"student",device)
        teacher,ttok=native.TRIAL.PANEL.open_role({"models":{"math31":plan["teacher"]}},"math31",device)
        with native.PROOF.action.steppable(student) as recv,native.PROOF.action.steppable(teacher) as donor:
            for q in plan["cases"]:
                sr=recv(q["input_ids"])
                tr=donor(q["input_ids"])
                target=q["expected_token"]
                current=int(sr.logits[0,-1].argmax())
                donor_token=int(tr.logits[0,-1].argmax())
                sg=sr.logits[0,-1].float()
                foils=[j["token"] for j in q["arithmetic_foils"] if j["token"]!=current and
                       float(sg[current]-sg[j["token"]])<=plan["max_recipient_action_gap"]]
                foil=max(foils,key=lambda tok_id:float(sg[tok_id])) if foils else None
                use_foil=foil if foil is not None else current
                words=[target,current,use_foil]
                linear=torch.nn.functional.linear
                views={"student_body_student_head":sr.logits,"teacher_body_teacher_head":tr.logits,
                       "teacher_body_student_head":linear(donor.hidden,student.lm_head.weight,student.lm_head.bias),
                       "student_body_teacher_head":linear(recv.hidden,teacher.lm_head.weight,teacher.lm_head.bias)}
                margins={role:native.ranking(z,*words) for role,z in views.items()}
                ml=margins["student_body_student_head"]
                row={"id":q["id"],"family":q["family"],"expected_stage":q["expected_stage"],
                     "expected_value":q["expected_scalar"],"native_token":tok.decode([current],skip_special_tokens=False),
                     "teacher_token":ttok.decode([donor_token],skip_special_tokens=False),
                     "foil_token":None if foil is None else tok.decode([foil],skip_special_tokens=False),
                     "full_vocab":margins}
                if current==target:
                    state="receiver_already_exact"
                elif donor_token!=target:
                    state="teacher_not_exact"
                elif native.TRIAL.MATH.rational(row["native_token"]) is None:
                    state="recipient_not_at_numeric_action"
                elif ml["target_minus_top"] < -plan["max_recipient_action_gap"] or foil is None:
                    state="no_competitive_numeric_pair"
                elif stats["branched"]>=plan["max_branched"]:
                    state="bounded_branch_budget"
                else:
                    natural=native.from_state(recv,tok,q,plan,sr,[])
                    control=native.from_state(recv,tok,q,plan,sr,[])
                    row["arms"]={"native":natural,"same_cache_control":control}
                    if native.old.all_tokens(natural)!=native.old.all_tokens(control):
                        state="native_aa_mismatch"
                    elif natural["strict"]:
                        state="baseline_already_strict"
                    else:
                        row["arms"].update(teacher=native.from_state(recv,tok,q,plan,sr,[],target),
                                           foil=native.from_state(recv,tok,q,plan,sr,[],foil))
                        state="branched"
                stats[state]+=1
                row["status"]=state
                out.append(row)
                write_json(WORK/"partial.json",{"protocol_sha256":sha(LOCK),"rows":out})
                print(q["id"],state,row["native_token"],row["teacher_token"],row["expected_value"],
                      {k:v["target_rank"] for k,v in margins.items()},
                      {k:native.old.brief(v) for k,v in row.get("arms",{}).items()},round(monotonic()-started,1),flush=True)
    raw=WORK/"raw.json"
    write_json(raw,{"protocol_sha256":sha(LOCK),"rows":out})
    wins=[r["id"] for r in out if r["status"]=="branched" and r["arms"]["teacher"]["strict"]
          and not r["arms"]["foil"]["strict"]]
    write_json(OUT,{"protocol_sha256":sha(LOCK),"raw_sha256":sha(raw),"states":stats,
                     "teacher_only_strict":wins,"independent_opened":False,
                     "rows":[r|{"arms":{k:native.old.brief(v) for k,v in r.get("arms",{}).items()}} for r in out]})
    print("verified state summary",sha(OUT),dict(stats),wins,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("freeze","run"))
    args=p.parse_args()
    config=freeze()
    if args.stage=="run":
        run(config)
