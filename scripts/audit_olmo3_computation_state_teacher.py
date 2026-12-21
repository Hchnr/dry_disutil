"""Compare genuine same-history teacher actions at verified arithmetic checkpoints."""

import argparse
from collections import Counter
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
import random
import re
from time import monotonic

import torch

from scripts import audit_olmo3_graft_native_arithmetic_pivots as old
from scripts.ifeval_run import sha, verify, write_json


TRIAL, GRAFT, PROOF = old.TRIAL, old.graft, old.PROOF
REPORT = old.REPORT / "staged_computation_teacher"
WORK = old.WORK / REPORT.name
INITIAL = REPORT / "initial_protocol.json"
LOCK, OUT = REPORT / "runtime_protocol.json", REPORT / "paired.json"
SPEC = Path("reports/delta_geometry/olmo3_think_complementarity/reciprocal_teacher_execution/protocol.json")
CAP, BATCH, B1_LIMIT, NEAR_GAP = 512, 6, 6, 8.
FAMILIES = ("threshold", "integer_order", "rolling")
CHECKPOINT = re.compile(r"(?im)^[ \t]*(?:[-*][ \t]+)?\*{0,2}S(?P<i>[1-9][0-9]*)\*{0,2}[ \t]*[:=][ \t]*\*{0,2}[ \t]*(?P<value>[+-]?\d+)(?![\d./])")


def formulation(family):
    if family == "threshold":
        return (
            "For each row (p, q), check the balance at the start of that row. If it is strictly greater than p, "
            "set the new balance to the old balance minus q. Otherwise set it to the old balance plus p. "
            "At the end, compute twice the final balance minus the opening balance."
        )
    if family == "integer_order":
        return (
            "For each row (p, q), add p to the current value, multiply that sum by q, and then take the floor "
            "of half of this product. The result is the new value. At the end, subtract the opening value "
            "from three times the final value."
        )
    return (
        "In each row (p, q), compute the new current value as twice the old current value minus the old previous "
        "value, then add p and subtract q. After computing it, the old current becomes the previous value. "
        "At the end, compute the final current value plus twice the final previous value."
    )


def reference(family, start, previous, rows):
    values, current = [], start
    for p,q in rows:
        if family == "threshold":
            current = current - q if current > p else current + p
        elif family == "integer_order":
            current = (current + p) * q // 2
        else:
            previous, current = current, 2*current - previous + p - q
        values.append(current)
    if family == "threshold":
        gold = 2*current-start
    elif family == "integer_order":
        gold = 3*current-start
    else:
        gold = current+2*previous
    return values,gold


def replay_oracle(family, start, previous, rows):
    from fractions import Fraction
    from math import floor
    if family == "threshold":
        states = [start]
        for boundary, removal in rows:
            before = states[-1]
            increment = boundary if before <= boundary else -removal
            states.append(before+increment)
        return states[1:], states[-1] + (states[-1]-states[0])
    if family == "integer_order":
        states = [start]
        for credit, factor in rows:
            states.append(floor(Fraction(factor,2)*states[-1]+Fraction(factor,2)*credit))
        return states[1:], sum([states[-1]]*3)-states[0]
    states = [previous,start]
    delta = start-previous
    for plus, minus in rows:
        delta += plus-minus
        states.append(states[-1]+delta)
    return states[2:], sum(states[-2:])+states[-2]


def build_cases(tok, teacher_tok, split, size):
    rng = random.Random(761023 if split == "development" else 802421)
    cases = []
    for family in FAMILIES:
        for index in range(size):
            start = rng.randint(8,24) if split=="development" else rng.randint(10,27)
            prior = start-rng.randint(1,5)
            count = 4 + index%2 if split=="development" else 5 + index%2
            if family=="threshold":
                lines = [(rng.randint(8,29),rng.randint(2,8)) for _ in range(count)]
            elif family=="integer_order":
                lines = [(rng.randint(-8,8),rng.choice((1,1,2,3))) for _ in range(count)]
            else:
                lines = [(rng.randint(1,6),rng.randint(1,6)) for _ in range(count)]
            checkpoints, gold = reference(family,start,prior,lines)
            if (checkpoints,gold)!=replay_oracle(family,start,prior,lines):
                raise ValueError("Independent arithmetic oracle disagreement")
            setting = f"The opening value is {start}."
            if family=="rolling":
                setting += f" The opening previous value is {prior}."
            table = "\n".join(f"{i}. ({p}, {q})" for i,(p,q) in enumerate(lines,1))
            prompt = (
                f"Solve the following staged calculation.\n\n{setting} {formulation(family)}\n\n{table}\n\n"
                "Show the running value after each row on a separate line, labeled S1:, S2:, and so on. "
                "Give one integer after each label. For the rolling rule, report the new current value at each step. "
                "Conclude with Answer: followed by the exact requested integer, then stop.\n\nSolution:\n"
            )
            ids = tok.encode(prompt,add_special_tokens=False).ids
            if ids != teacher_tok.encode(prompt,add_special_tokens=False).ids:
                raise ValueError("Teacher and student prompt encodings differ")
            cases.append({"id":f"computation-{split}-{family}-{index:02d}","family":family,
                          "input_ids":ids,"gold":str(gold),"checkpoints":checkpoints,"rows":lines,
                          "start":start,"previous":prior,"question":prompt})
    return cases


def freeze():
    if LOCK.exists():
        plan=old.READ(LOCK)
        for path,digest in plan["pins"].items():
            verify(Path(path),digest)
        return plan
    if INITIAL.exists():
        original=old.READ(INITIAL)
        holds=WORK/"independent_sealed.json"
        verify(holds,original["independent_sha256"])
        plan=original | {"pins":original["pins"] | {str(Path(__file__)):sha(Path(__file__)),str(INITIAL):sha(INITIAL)},
                         "runtime_correction":"Preserve the initial prompts, preregistered checkpoints and sealed "
                         "examples. Cross head diagnostics apply each actual vocabulary matrix directly to a "
                         "saved normalized body vector so tracing hooks cannot overwrite that vector. No inference "
                         "outcomes existed when correcting the runtime."}
        write_json(LOCK,plan)
        print("frozen runtime correction",sha(LOCK),len(plan["cases"]),sha(holds),flush=True)
        return plan
    spec=old.READ(GRAFT.MODEL)
    math=old.READ(SPEC)["models"]["math31"]
    vocab=Path(spec["path"])/"tokenizer.json"
    donor_vocab=Path(math["path"])/"tokenizer.json"
    verify(vocab,spec["files"]["tokenizer.json"])
    verify(donor_vocab,math["tokenizer_sha256"])
    tokenizers=[old.Tokenizer.from_file(str(p)) for p in (vocab,donor_vocab)]
    development=build_cases(*tokenizers,"development",6)
    independent=build_cases(*tokenizers,"independent",4)
    if {tuple(q["input_ids"]) for q in development}&{tuple(q["input_ids"]) for q in independent}:
        raise ValueError("Cross-split prompt overlap")
    if any(any(tokenizers[0].id_to_token(i)!=tokenizers[1].id_to_token(i) for i in q["input_ids"])
           for q in development+independent):
        raise ValueError("Input contains a role-dependent token")
    REPORT.mkdir(parents=True,exist_ok=True)
    WORK.mkdir(parents=True,exist_ok=True,mode=0o700)
    holdout=WORK/"independent_sealed.json"
    write_json(holdout,{"rows":independent,"evaluated":False})
    holdout.chmod(0o600)
    plan={"pins":{str(p):sha(p) for p in (Path(__file__),GRAFT.MODEL,SPEC,vocab,donor_vocab,
                                         Path(TRIAL.__file__),Path(PROOF.action.__file__),Path(PROOF.__file__))},
          "cases":development,"independent_count":len(independent),"independent_sha256":sha(holdout),
          "independent_opened":False,"cap":CAP,"batch":BATCH,"gpu":2,"stops":TRIAL.bench.STOPS,
          "student":spec,"teacher":math,"max_single_cases":B1_LIMIT,"max_recipient_action_gap":NEAR_GAP,
          "physical_gate_distinct_strict":2,
          "scope":"Fresh development only. Compare native BF16 teacher/student on identical prompts. Require a "
                  "native teacher strict correct+EOS including all correct named checkpoints, and native "
                  "recipient failure. Retest eligible examples in current B1. The first incorrect named "
                  "intermediate checkpoint after verified preceding checkpoints is a one-token numeric "
                  "change. A plausible neighboring incorrect digit is the equal-cost foil. The correct "
                  "digit must be full-vocabulary top-1 of the Math3.1 model under precisely the cached "
                  "recipient history and within eight recipient logits. Score all four head/body "
                  "combinations under that history. Use an exact clone A/A before releasing either single "
                  "action. Strict answer+natural EOS on the teacher arm and neither control is required "
                  "on at least two development cases before any potential writeback. Keep holdout sealed."}
    write_json(LOCK,plan)
    print("frozen",sha(LOCK),len(development),len(independent),sha(holdout),flush=True)
    return plan


def score_checkpoints(tok,q,tokens):
    text=tok.decode(tokens,skip_special_tokens=False)
    seen={}
    for match in CHECKPOINT.finditer(text):
        i=int(match["i"])
        if i not in seen:
            seen[i]={"value":int(match["value"]),"span":list(match.span("value"))}
    return text,seen


def proof_complete(tok,q,result):
    _,marks=score_checkpoints(tok,q,result["tokens"])
    return [marks.get(i,{}).get("value") for i in range(1,len(q["checkpoints"])+1)]==q["checkpoints"]


def get_action(tok,q,native,plan):
    text,marks=score_checkpoints(tok,q,native["tokens"])
    for i,expected in enumerate(q["checkpoints"],1):
        entry=marks.get(i)
        if entry is None:
            return None,"missing_prior_checkpoint"
        actual=entry["value"]
        if actual==expected:
            continue
        left,right=entry["span"]
        offsets={len(tok.decode(native["tokens"][:j],skip_special_tokens=False)):j for j in range(len(native["tokens"])+1)}
        if left not in offsets or right not in offsets:
            return None,"integer_crosses_token_boundary"
        lo,hi=offsets[left],offsets[right]
        current=native["tokens"][lo:hi]

        def encode(value):
            return tok.encode(str(value),add_special_tokens=False).ids

        target=encode(expected)
        differing=[j for j,(x,y) in enumerate(zip(current,target)) if x!=y]
        if len(current)!=len(target) or len(differing)!=1:
            return None,"not_a_one_token_difference"
        index=differing[0]
        for replacement in (expected+1,expected-1,expected+2,expected-2,actual+1):
            if replacement in (expected,actual):
                continue
            foil=encode(replacement)
            if (len(foil)==len(target) and foil[:index]==target[:index] and foil[index+1:]==target[index+1:]
                    and foil[index] not in (current[index],target[index])):
                edits=(target[index],foil[index],current[index])
                if set(edits)&set(plan["stops"]):
                    continue
                for whole,value in ((target,expected),(foil,replacement)):
                    text_swap=tok.decode(native["tokens"][:lo]+whole+native["tokens"][hi:],skip_special_tokens=False)
                    if text_swap!=text[:left]+str(value)+text[right:]:
                        return None,"token_mutation_changes_format"
                pivot=lo+index
                return ({"checkpoint":i,"expected":expected,"actual":actual,"foil_value":replacement,
                         "offset":pivot,"teacher_token":target[index],"native_token":current[index],"foil_token":foil[index]},
                        "ok")
        return None,"no_equal_length_numeric_foil"
    return None,"no_incorrect_checkpoint"


def from_state(step,tok,q,plan,state,prefix,instruction=None):
    cache=deepcopy(state.past_key_values)
    tokens=list(prefix)
    if instruction is not None:
        tokens.append(instruction)
        state=step([instruction],cache)
        cache=state.past_key_values
    while len(tokens)<plan["cap"]:
        selected=int(state.logits[0,-1].argmax())
        tokens.append(selected)
        if selected in plan["stops"] or len(tokens)==plan["cap"]:
            break
        state=step([selected],cache)
        cache=state.past_key_values
    return TRIAL.score(tok,q,tokens)


def ranking(logits,target,current,foil):
    scores=logits.reshape(-1).float()
    winner=int(scores.argmax())
    return {"top1":winner,"target_rank":int((scores>scores[target]).sum())+1,
            "target_minus_top":float(scores[target]-scores[winner]),
            "target_minus_native":float(scores[target]-scores[current]),
            "foil_minus_native":float(scores[foil]-scores[current])}


def at_prefix(step,q,prefix,require_native):
    state=step(q["input_ids"])
    for index,token in enumerate(prefix):
        if require_native and int(state.logits[0,-1].argmax())!=token:
            return None,index
        state=step([token],state.past_key_values)
    return state,None


@torch.inference_mode()
def run(plan):
    if OUT.exists():
        verify(LOCK,old.READ(OUT)["protocol_sha256"])
        return
    started=monotonic()
    with GRAFT.prior.gpu_lease(plan["gpu"]) as device:
        student,tok=GRAFT.prior.model({"models":{"student":plan["student"]}},"student",device)
        teacher,_=TRIAL.PANEL.open_role({"models":{"math31":plan["teacher"]}},"math31",device)
        measurements={}
        for name,net in (("student",student),("teacher",teacher)):
            collected=[]
            with old.TRIAL.olmo_layer_rope(net):
                for k in range(0,len(plan["cases"]),plan["batch"]):
                    selected=plan["cases"][k:k+plan["batch"]]
                    rows=TRIAL.run_batch(net,tok,selected,plan)
                    collected.extend(rows)
                    print(name,len(collected),sum(r["strict"] for r in collected),round(monotonic()-started,1),flush=True)
            measurements[name]={r["id"]:r for r in collected}
            write_json(WORK/f"{name}_native.json",{"protocol_sha256":sha(LOCK),"rows":collected})
        ready=[]
        reasons=Counter()
        for q in plan["cases"]:
            before=measurements["student"][q["id"]]
            source=measurements["teacher"][q["id"]]
            if not source["strict"] or not proof_complete(tok,q,source):
                reasons["teacher_not_strict_with_all_checkpoints"]+=1
                continue
            if before["strict"]:
                reasons["student_already_strict"]+=1
                continue
            action,reason=get_action(tok,q,before,plan)
            reasons[reason]+=1
            if action:
                ready.append(q)
        observations=[]
        print("B6 prescreen",dict(reasons),len(ready),flush=True)
        with PROOF.action.steppable(student) as receiver, PROOF.action.steppable(teacher) as donor:
            for q in ready[:plan["max_single_cases"]]:
                baseline=from_state(receiver,tok,q,plan,receiver(q["input_ids"]),[])
                row={"id":q["id"],"family":q["family"],"baseline":baseline}
                if baseline["strict"]:
                    row["status"]="b1_already_strict"
                else:
                    change,reason=get_action(tok,q,baseline,plan)
                    if change is None:
                        row["status"]=reason
                    else:
                        row["action"]=change
                        prefix=baseline["tokens"][:change["offset"]]
                        state,where=at_prefix(receiver,q,prefix,True)
                        if state is None:
                            row.update(status="native_prefix_mismatch",first_difference=where)
                        else:
                            ref,_=at_prefix(donor,q,prefix,False)
                            ids=[change[k] for k in ("teacher_token","native_token","foil_token")]
                            apply_head=torch.nn.functional.linear
                            controls={"student_body_student_head":state.logits,"teacher_body_teacher_head":ref.logits,
                                      "teacher_body_student_head":apply_head(
                                          donor.hidden,student.lm_head.weight,student.lm_head.bias),
                                      "student_body_teacher_head":apply_head(
                                          receiver.hidden,teacher.lm_head.weight,teacher.lm_head.bias)}
                            row["margins"]={k:ranking(v,*ids) for k,v in controls.items()}
                            ss=row["margins"]["student_body_student_head"]
                            tt=row["margins"]["teacher_body_teacher_head"]
                            if tt["top1"]!=ids[0] or ss["target_minus_top"] < -plan["max_recipient_action_gap"]:
                                row["status"]="not_teacher_top1_or_competitive"
                            else:
                                native=from_state(receiver,tok,q,plan,state,prefix)
                                exact=old.all_tokens(native)==old.all_tokens(baseline)
                                row["native_aa"]=exact
                                row["arms"]={"native":native}
                                if exact:
                                    row["arms"].update(teacher=from_state(receiver,tok,q,plan,state,prefix,ids[0]),
                                                       foil=from_state(receiver,tok,q,plan,state,prefix,ids[-1]))
                                    row["status"]="compared"
                                else:
                                    row["status"]="native_aa_mismatch"
                observations.append(row)
                write_json(WORK/"b1_partial.json",{"protocol_sha256":sha(LOCK),"rows":observations})
                print(q["id"],row["status"],row.get("margins",{}),
                      {k:old.brief(v) for k,v in row.get("arms",{}).items()},flush=True)
    raw=WORK/"b1_branches.json"
    write_json(raw,{"protocol_sha256":sha(LOCK),"rows":observations})
    wins=[r["id"] for r in observations if r["status"]=="compared"
          and r["arms"]["teacher"]["strict"] and not r["arms"]["foil"]["strict"] and not r["arms"]["native"]["strict"]]
    report={"protocol_sha256":sha(LOCK),"native_hashes":{r:sha(WORK/f"{r}_native.json") for r in measurements},
            "raw_branches_sha256":sha(raw),"native_counts":{r:Counter(old.status(v) for v in pairs.values())
                                                            for r,pairs in measurements.items()},
            "native_proof_complete":{r:sum(proof_complete(tok,q,pairs[q["id"]]) for q in plan["cases"])
                                     for r,pairs in measurements.items()},
            "b6_prescreen_reasons":reasons,"b1_eligible":len(ready),"b1_screened":len(observations),
            "b1_statuses":Counter(x["status"] for x in observations),"teacher_only_strict":wins,
            "physical_gate":len(wins)>=plan["physical_gate_distinct_strict"],"independent_opened":False,
            "branches":[r|{"baseline":old.brief(r["baseline"]),
                           "arms":{k:old.brief(z) for k,z in r.get("arms",{}).items()}} for r in observations]}
    write_json(OUT,report)
    print("final",sha(OUT),report["native_counts"],report["b1_statuses"],wins,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("freeze","run"))
    args=parser.parse_args()
    config=freeze()
    if args.stage=="run":
        run(config)
