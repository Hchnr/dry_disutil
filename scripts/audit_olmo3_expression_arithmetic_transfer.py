"""Run causal action transfer on independent exact arithmetic-expression families."""

import argparse
from collections import Counter
from pathlib import Path
import random
from time import monotonic

import torch

from scripts import audit_olmo3_sequential_arithmetic_transfer as previous
from scripts.ifeval_run import sha, verify, write_json


NATIVE=previous.NATIVE
REPORT=NATIVE.REPORT/"exact_expression_transfer"
WORK=NATIVE.WORK/"exact_expression_transfer"
LOCK,OUT=REPORT/"protocol.json",REPORT/"paired.json"
BUDGET,MAX_CASES=96,4


def expression_cases(tok,teacher_tok):
    rng=random.Random(812703)
    seen=set()
    registry=[]
    for index in range(32):
        for family in ("product","product_difference"):
            while True:
                a,b=rng.randint(17,41),rng.randint(13,34)
                c,d=(rng.randint(6,16),rng.randint(7,18)) if family=="product_difference" else (0,0)
                inputs=(a,b,c,d)
                stage_one=a*b-c*d
                target=previous.numeric(tok,stage_one)
                if inputs not in seen and stage_one>75 and target is not None:
                    seen.add(inputs)
                    break
            plus,again,minus=(rng.randint(lo,hi) for lo,hi in ((3,17),(2,11),(2,13)))
            y,z=stage_one+plus,stage_one+plus+again
            gold=z-minus
            verify_one=sum([a]*b)-sum([c]*d)
            if (verify_one,verify_one+plus,verify_one+plus+again,verify_one+plus+again-minus)!=(stage_one,y,z,gold):
                raise ValueError("Independent arithmetic implementations differ")
            short=f"{a} * {b}"
            if c:
                short=f"({a} * {b}) - ({c} * {d})"
            prompt=(
                f"Solve this exact integer computation.\n\nS1 = {short}\nS2 = S1 + {plus}\n"
                f"S3 = S2 + {again}\nFinal result = S3 - {minus}\n\nComplete the first calculation below. "
                "Then give the next two values on separate lines labeled S2: and S3:. End with the final result "
                "on a line starting Answer:, then stop.\n\n"
                f"S1: {short} = "
            )
            ids=tok.encode(prompt,add_special_tokens=False).ids
            alter=(stage_one-b,stage_one+b,stage_one+1,stage_one-1,stage_one+2,stage_one-2)
            foils=[{"value":n,"token":token} for n in dict.fromkeys(alter)
                   if n!=stage_one and (token:=previous.numeric(tok,n)) is not None]
            tokens=[target]+[x["token"] for x in foils]
            if ids!=teacher_tok.encode(prompt,add_special_tokens=False).ids or any(
                    tok.id_to_token(i)!=teacher_tok.id_to_token(i) for i in ids+tokens):
                raise ValueError("Mismatched prompt or arithmetic token meanings")
            registry.append({"id":f"expression-development-{family}-{index:02d}","family":family,
                             "input_ids":ids,"question":prompt,"operands":inputs,
                             "gold":str(gold),"checkpoints":[stage_one,y,z],"rows":[[a,b],[plus,0],[again,0]],
                             "target":{"stage":1,"gold":stage_one,"token":target,"foils":foils}})
    return registry


def freeze():
    old=NATIVE.freeze()
    if LOCK.exists():
        plan=NATIVE.old.READ(LOCK)
        for p,digest in plan["pins"].items():
            verify(Path(p),digest)
        return plan
    vocab_paths=[Path(old[role]["path"])/"tokenizer.json" for role in ("student","teacher")]
    rt,tt=[NATIVE.old.Tokenizer.from_file(str(p)) for p in vocab_paths]
    cases=expression_cases(rt,tt)
    report_input=(Path(__file__),NATIVE.LOCK,previous.LOCK,previous.OUT,Path(previous.__file__),*vocab_paths)
    plan={"pins":{str(p):sha(p) for p in report_input},"gpu":2,"cases":cases,
          "student":old["student"],"teacher":old["teacher"],"stops":old["stops"],"budget":BUDGET,
          "max_gap":old["max_recipient_action_gap"],"max_cases":MAX_CASES,"fixed_independent_opened":False,
          "scope":"Fresh independently generated development. Two exact computation families, product and "
                  "difference of products. A repeated-addition reference checks every stage. Hold the actual "
                  "student compute prefix fixed to the explicitly unfinished first expression, an early "
                  "nonfinal integer-valued state. Both Math3.1 and the teacher-body→student-head projection must "
                  "correctly choose the numeric target top-1. Student must choose a different numeric token, "
                  "and both source and same-one-token wrong foil must remain within eight recipient logits. "
                  "At most four in family-balanced fixed order, exact native double A/A and matched variants. "
                  "A second intervention is allowed only after a new incorrect S2 freely emitted, retaining "
                  "one more independently scored free checkpoint. Neither S3 nor final result is forced."}
    REPORT.mkdir(parents=True,exist_ok=True)
    WORK.mkdir(parents=True,exist_ok=True,mode=0o700)
    write_json(LOCK,plan)
    print("independent expression families frozen",len(cases),sha(LOCK),flush=True)
    return plan


@torch.inference_mode()
def run(plan):
    if OUT.exists():
        verify(LOCK,NATIVE.old.READ(OUT)["protocol_sha256"])
        return
    revealed,branches=[],[]
    with NATIVE.GRAFT.prior.gpu_lease(plan["gpu"]) as device:
        student,rt=NATIVE.GRAFT.prior.model({"models":{"student":plan["student"]}},"student",device)
        teacher,tt=NATIVE.TRIAL.PANEL.open_role({"models":{"math31":plan["teacher"]}},"math31",device)
        with NATIVE.PROOF.action.steppable(student) as recv,NATIVE.PROOF.action.steppable(teacher) as donor:
            by_family={"product":[],"product_difference":[]}
            for q in plan["cases"]:
                sr,tr=recv(q["input_ids"]),donor(q["input_ids"])
                values=previous.compare_heads(recv,donor,student,teacher,sr,tr,rt,q["target"],plan["max_gap"])
                revealed.append({"id":q["id"],"family":q["family"],"target_value":q["target"]["gold"],**values})
                if values["status"]=="eligible":
                    by_family[q["family"]].append((q,values))
            # Interleave first eligible cases from the two declared families.
            selection=[]
            for index in range(max(map(len,by_family.values()))):
                selection.extend(family[index] for family in by_family.values() if len(family)>index)
            candidates=selection[:plan["max_cases"]]
            write_json(WORK/"screen.json",{"protocol_sha256":sha(LOCK),"rows":revealed})
            print("screen",Counter(r["status"] for r in revealed),[q["id"] for q,_ in candidates],flush=True)
            for q,values in candidates:
                raw=previous.follow(plan,q,recv,donor,student,teacher,rt,tt,values)
                branches.append(raw)
                write_json(WORK/"partial.json",{"protocol_sha256":sha(LOCK),"rows":branches})
                print(q["id"],raw["status"],raw.get("second_status"),
                      {role: previous.brief(rt,q,z,1+int(role in ("teacher_twice","teacher_then_foil","second_native_replay")))
                       for role,z in raw["arms"].items()},flush=True)
    raw_path=WORK/"interventions.json"
    write_json(raw_path,{"protocol_sha256":sha(LOCK),"rows":branches})
    mapping={q["id"]:q for q in plan["cases"]}
    rows=[r|{"arms":{role:previous.brief(rt,mapping[r["id"]],z,
                                         1+int(role in ("teacher_twice","teacher_then_foil","second_native_replay")))
                       for role,z in r["arms"].items()}} for r in branches]
    write_json(OUT,{"protocol_sha256":sha(LOCK),"screen_sha256":sha(WORK/"screen.json"),
                    "raw_receipt_sha256":sha(raw_path),"states":Counter(r["status"] for r in revealed),
                    "family_states":{family:Counter(r["status"] for r in revealed if r["family"]==family)
                                     for family in by_family},"interventions":rows,"fixed_independent_opened":False})
    print("sealed",sha(OUT),Counter(r["status"] for r in branches),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("freeze","run"))
    a=p.parse_args()
    plan=freeze()
    if a.stage=="run":
        run(plan)
