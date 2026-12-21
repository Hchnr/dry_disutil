"""Check whether a teacher-derived arithmetic memo survives into the student's own answer."""

import argparse
import re
from collections import Counter
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from tokenizers import Tokenizer

from scripts import olmo3_verified_arithmetic_argument as argument
from scripts import olmo3_verified_proof_transport as proof
from scripts.ifeval_run import sha, verify, write_json

PREVIOUS = proof.previous
BENCH = PREVIOUS.bench
REPORT = PREVIOUS.REPORT / "phase_arithmetic_memo"
WORK = PREVIOUS.WORK / REPORT.name
LOCK = REPORT / "protocol.json"
FIT = REPORT / "fit.json"
CANDIDATE = REPORT / "candidate.json"
ARCHIVE = BENCH.gsm.LOCK
SOURCE = BENCH.gsm.WORK / "math31.json"
QUOTA = 12
CAP = 384
MEMO = "\n\n{a} {op} {b} = {c}\n\n"
PHASE_END = re.compile(r"</think>\s*$")


def code(tok,text):
    return tok.encode(text,add_special_tokens=False).ids


def equation_key(row):
    left,right = row["a"],row["b"]
    if row["op"] in "+*":
        left,right = sorted((left,right))
    return [str(left),row["op"],str(right),str(row["c"])]


def memo_variants(tok,row):
    a,b,c,op = (row[k] for k in ("a","b","c","op"))
    if any(x.denominator!=1 or not 0<=x<=1_000_000 for x in (a,b,c)):
        return None
    correct = MEMO.format(a=a,b=b,c=c,op=op)
    tokens = code(tok,correct)
    for delta in (1,-1,2,-2,3,-3):
        changed = b+delta
        if changed<0 or (op=="/" and changed==0):
            continue
        result = proof.OPS[op](a,changed)
        if result.denominator!=1 or result<0 or result==c:
            continue
        wrong = MEMO.format(a=a,b=changed,c=result,op=op)
        alternative = code(tok,wrong)
        same_format = re.sub(r"[0-9]","#",wrong)==re.sub(r"[0-9]","#",correct)
        if len(alternative)!=len(tokens) or not same_format:
            continue
        unresolved = MEMO.format(a=a,b=b,c="?",op=op)
        masked = code(tok,unresolved)
        return {"donor_text":correct,"donor_block":tokens,"corrupted_text":wrong,"corrupted_block":alternative,
                "masked_text":unresolved if len(masked)==len(tokens) else None,
                "masked_block":masked if len(masked)==len(tokens) else None,"force_length":len(tokens),
                "teacher_operation":equation_key(row)}
    return None


def freeze():
    if LOCK.exists():
        result = BENCH.read(LOCK)
        for filepath,digest in result["pins"].items():
            verify(Path(filepath),digest)
        return result
    last = PREVIOUS.freeze()
    source = BENCH.read(SOURCE)
    verify(ARCHIVE,source["protocol_sha256"])
    archive = BENCH.read(ARCHIVE)
    teacher = {row["id"]:row for row in source["rows"]}
    tok = Tokenizer.from_file(str(Path(last["models"]["student"]["path"])/"tokenizer.json"))
    excluded_texts = {BENCH.gsm.rate.diag.words(q["question"]) for q in last["holdout"]+last["support"]}
    ranked = sorted(archive["cases"],key=lambda q:sha256(f"phase-memo-v1/{q['id']}".encode()).digest())
    choices = []
    for case in ranked:
        key = case["id"]
        r = teacher[key]
        if not r["strict"] or str(r["answer"])!=case["gold"]:
            continue
        if BENCH.gsm.rate.diag.words(case["question"]) in excluded_texts:
            continue
        parsed = argument.indexed_equations(r["text"])
        usable = [x for step in reversed(parsed) if str(step["c"])==case["gold"]
                  and (x:=memo_variants(tok,step)) is not None]
        if not usable:
            continue
        memo = usable[0]
        if any(k in last["stops"] for k in memo["donor_block"]+memo["corrupted_block"]):
            raise ValueError("The equation memo includes a native stop")
        prompt = PREVIOUS.PROMPT+case["question"].strip()+"\n\nSolution:\n"
        q = {k:case[k] for k in ("id","question","gold","author_row_index")}
        q.update(prompt=prompt,input_ids=code(tok,prompt))
        choices.append({"case":q,"memo":memo,"teacher_native_answer":r["answer"],"teacher_native_finish":r["finish"]})
        if len(choices)==QUOTA:
            break
    if len(choices)!=QUOTA:
        raise ValueError(f"Separate archive has only {len(choices)} compatible exact memos")
    paths = (Path(__file__),ARCHIVE,SOURCE,PREVIOUS.LOCK,Path(PREVIOUS.__file__),Path(proof.__file__),Path(argument.__file__),
             Path(proof.action.__file__),Path("src/drydistill/olmo_rope.py"))
    result = {"pins":{str(p):sha(p) for p in paths},"supports":choices,"cap":CAP,"stops":last["stops"],"holdout_count":len(last["holdout"]),
              "student_competition_max_gap":8.0,"max_changed_readout_rows":8,"row_relative_limit":0.12,
              "selection": "Hash-order previously archived independent questions; use the last verified binary integer "
                           "equation ending in the correct result in the strict native Math3.1 trajectory. No new receiver outcomes "
                           "enter cohort selection. Exclude all earlier short-arithmetic support/holdout normalized questions.",
              "boundary": "The original unforced native student must reach its first closing think tag with sufficient cap "
                          "remaining, and have either independently expressed the exact result or verified the teacher equation "
                          "before the tag. Only a subsequently failing native trajectory enters cloned probes. Use an equally "
                          "formatted exact but input-wrong recalculated memo and a masked-result memo when its token budget "
                          "matches. All arms regenerate a real final answer and natural EOS, and use the same 384-token cap."}
    REPORT.mkdir(parents=True,exist_ok=True)
    WORK.mkdir(parents=True,exist_ok=True,mode=0o700)
    write_json(LOCK,result)
    print("frozen",len(choices),Counter(e["memo"]["teacher_operation"][1] for e in choices),sha(LOCK),flush=True)
    return result


def native_boundary(step,tok,q,config,memo):
    state = step(q["input_ids"])
    emitted,frames,tag = [],[],None
    for _ in range(config["cap"]):
        token = int(state.logits[0,-1].argmax())
        if tag is None:
            frames.append(step.frame(state,token))
        emitted.append(token)
        if token in config["stops"] or len(emitted)==config["cap"]:
            break
        state = step([token],state.past_key_values)
        if tag is not None or not PHASE_END.search(tok.decode(emitted[-10:],skip_special_tokens=False)):
            continue
        text = tok.decode(emitted,skip_special_tokens=False).rsplit("</think>",1)[0]
        exact_declaration = str(PREVIOUS.MATH.final_rational(text))==q["gold"]
        found_equations = argument.indexed_equations(text)
        exact_equation = memo["teacher_operation"] in [equation_key(x) for x in found_equations]
        tag = {"offset":len(emitted),"exact_before_tag_declaration":exact_declaration,
               "exact_before_tag_teacher_operation":exact_equation,"hidden":step.hidden,
               "snapshot":SimpleNamespace(logits=state.logits,past_key_values=deepcopy(state.past_key_values))}
    return PREVIOUS.score(tok,q,emitted),tag,frames


def continuation_answer(tok,q,result,boundary,dose):
    own = tok.decode(result["tokens"][boundary+dose:],skip_special_tokens=False)
    owned = PREVIOUS.MATH.final_rational(own.rsplit("</think>",1)[-1])
    result["answer_after_forced_memo"] = None if owned is None else str(owned)
    result["strict_after_forced_memo"] = str(owned)==q["gold"] and result["terminal"] is not None
    return result


@torch.inference_mode()
def run(config,gpu):
    output = WORK/f"experiment_gpu{gpu}.json"
    saved = WORK/f"frames_gpu{gpu}.pt"
    if output.exists():
        receipt = BENCH.read(output)
        verify(LOCK,receipt["protocol_sha256"])
        verify(saved,receipt["frames_sha256"])
        return
    last = PREVIOUS.freeze()
    net,tok = PREVIOUS.open_role(last,"student",torch.device(f"cuda:{gpu}"))
    result,witness = {},{}
    with proof.action.steppable(net) as step:
        for item in config["supports"][gpu-3::2]:
            q,memo = item["case"],item["memo"]
            key = q["id"]
            native,tag,frames = native_boundary(step,tok,q,config,memo)
            info = {"native":native,"audit":None,"branches":[]}
            result[key] = info
            if tag is None:
                print(gpu,key,"no closing think tag",native["strict"],flush=True)
                continue
            offset = tag["offset"]
            info["audit"] = {k:v for k,v in tag.items() if k not in ("hidden","snapshot")}
            before = tag["exact_before_tag_declaration"] or tag["exact_before_tag_teacher_operation"]
            if native["strict"] or not before or offset+memo["force_length"]+16>config["cap"]:
                print(gpu,key,"skip",offset,"exact before",before,"native strict",native["strict"],flush=True)
                continue
            prefix = native["tokens"][:offset]
            step.hidden = tag["hidden"]
            dose = memo["force_length"]
            equal_native,native_actions,_ = proof.branch_rollout(step,tok,q,config,tag["snapshot"],prefix,native["tokens"][offset:offset+dose])
            donor,actions,suffix_frames = proof.branch_rollout(step,tok,q,config,tag["snapshot"],prefix,memo["donor_block"],True)
            control,_,_ = proof.branch_rollout(step,tok,q,config,tag["snapshot"],prefix,memo["corrupted_block"])
            masked = None
            if memo["masked_block"]:
                masked = proof.branch_rollout(step,tok,q,config,tag["snapshot"],prefix,memo["masked_block"])[0]
            donor = continuation_answer(tok,q,donor,offset,dose)
            control = continuation_answer(tok,q,control,offset,dose)
            masked = continuation_answer(tok,q,masked,offset,dose) if masked is not None else None
            edited = [x for x in actions if x["token"]!=x["native"]]
            same = equal_native==native and all(x["token"]==x["native"] for x in native_actions)
            causal = (donor["strict_after_forced_memo"] and not control["strict_after_forced_memo"]
                      and (masked is None or not masked["strict_after_forced_memo"]) and same)
            enough = (bool(edited) and max(x["gap"] for x in edited)<=config["student_competition_max_gap"]
                      and len({x["token"] for x in edited})<=config["max_changed_readout_rows"])
            report = {"proposal":memo|{"offset":offset},"native":equal_native,"donor":donor,"wrong_equation":control,
                      "masked_equation":masked,"native_exact":same,"teacher_specific_strict":causal,
                      "fit_competitive":enough,"required_actions":edited}
            info["branches"].append(report)
            if causal and enough:
                witness[key] = {"trial":report,"frames":frames+suffix_frames}
            print(gpu,key,"boundary",offset,"verified",before,"native exact",same,"strict",
                  donor["strict_after_forced_memo"],control["strict_after_forced_memo"],
                  None if masked is None else masked["strict_after_forced_memo"],"competitive",enough,flush=True)
    torch.save(witness,saved)
    write_json(output,{"protocol_sha256":sha(LOCK),"frames_sha256":sha(saved),"gpu":gpu,"cases":result})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("freeze","probe","fit"))
    parser.add_argument("--gpu",type=int,choices=(3,4))
    args = parser.parse_args()
    config = freeze()
    if args.mode=="freeze":
        return
    if args.gpu is None:
        parser.error("GPU mode requires --gpu")
    with PREVIOUS.device_lease(args.gpu):
        if args.mode=="probe":
            run(config,args.gpu)
        else:
            with patch.multiple(proof,REPORT=REPORT,WORK=WORK,LOCK=LOCK,FIT=FIT,CANDIDATE=CANDIDATE):
                proof.fit(config,args.gpu)


if __name__ == "__main__":
    main()
