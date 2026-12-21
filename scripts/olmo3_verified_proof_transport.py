"""Transport teacher-native arithmetic proof blocks at verified student equation anchors."""

import argparse
from copy import deepcopy
from fractions import Fraction
from pathlib import Path
import re
from unittest.mock import patch

from tokenizers import Tokenizer
import torch

from scripts import olmo3_short_math_action_fit as action
from scripts import olmo3_short_math_action_transfer as previous
from scripts.ifeval_run import sha, verify, write_json

BENCH = previous.bench
REPORT = previous.REPORT / "verified_proof_transport"
WORK = previous.WORK / "verified_proof_transport"
LOCK = REPORT / "protocol.json"
FIT = REPORT / "fit.json"
CANDIDATE = REPORT / "candidate.json"
MAX_PROPOSALS, MAX_BLOCK = 4, 32
MAX_CHANGED_ROWS = 12
ROWS_RELATIVE_LIMIT = 0.12
OPS = {"+": lambda a,b:a+b, "-": lambda a,b:a-b, "*": lambda a,b:a*b, "/": lambda a,b:a/b}
ALIASES = {r"\times":"*",r"\cdot":"*","×":"*",r"\div":"/","÷":"/","−":"-"}
NUM = r"\$?\s*\d+(?:,\d{3})*(?:\.\d+)?(?:\s*/\s*\d+|%)?"
UNIT = r"(?:[ \t]+[A-Za-z]+(?:[/ ][A-Za-z]+){0,2})?"
EQUATION = re.compile(rf"(?P<a>{NUM}){UNIT}\s*(?P<op>[+*/-])\s*(?P<b>{NUM}){UNIT}\s*=\s*(?P<c>{NUM})")
ANSWER = re.compile(r"(?im)(?:^\s*(?:final\s+)?answer\s*:|\\boxed\s*\{|</?think>)")


def number(text):
    value = re.sub(r"[$,\s]", "", text)
    return Fraction(value[:-1])/100 if value.endswith("%") else Fraction(value)


def equation_positions(line):
    for name, symbol in ALIASES.items():
        line = line.replace(name, symbol.ljust(len(name)))
    start = 0
    found = []
    while term := EQUATION.search(line, start):
        start = term.start("b")
        try:
            a,b,c = (number(term[key]) for key in ("a","b","c"))
            op = term['op']
            if OPS[op](a,b) != c:
                continue
        except (ValueError, ZeroDivisionError):
            continue
        if op in "+*":
            a,b = sorted((a,b))
        found.append(((str(a),op,str(b),str(c)),term.end("c")))
    return found


def equations(line):
    return tuple(dict.fromkeys(e for e,_ in equation_positions(line)))


def line_index(tok, tokens):
    text = tok.decode(tokens,skip_special_tokens=False)
    boundaries = [len(tok.decode(tokens[:i],skip_special_tokens=False)) for i in range(len(tokens)+1)]
    result = []
    cursor = 0
    for line in text.splitlines(keepends=True):
        start, end = cursor, cursor + len(line.rstrip("\r\n"))
        cursor += len(line)
        body = line.rstrip("\r\n")
        if not body.strip():
            continue
        following = next((i for i,k in enumerate(boundaries) if k >= end),None)
        if following is None or text[end:boundaries[following]].strip():
            continue
        anchors = []
        for equation, pos in equation_positions(body):
            boundary = start+pos
            stop = next((i for i,k in enumerate(boundaries) if k >= boundary),None)
            if stop is not None and re.fullmatch(r"[\s$.,})\\]*",text[boundary:boundaries[stop]]) is not None:
                anchors.append((equation,stop))
        result.append({"start":start,"end":end,"token_end":following,"text":body,"equations":equations(body),
                       "anchors":anchors})
    return result


def corrupted(tok, tokens, source_text):
    """Make one single-token proof perturbation while preserving its length and line layout."""
    earlier = {e for line in source_text.splitlines() for e in equations(line)}
    for offset in range(len(tokens)-1,-1,-1):
        token_text = tok.decode([tokens[offset]],skip_special_tokens=False)
        if re.fullmatch(r"[0-9]+",token_text) is None:
            continue
        replacement = tok.encode(token_text[:-1]+str((int(token_text[-1])+1)%10),add_special_tokens=False).ids
        if len(replacement) != 1:
            continue
        modified = tokens[:offset]+replacement+tokens[offset+1:]
        text = tok.decode(modified,skip_special_tokens=False)
        newer = {e for line in text.splitlines() for e in equations(line)}
        if earlier-newer and ANSWER.search(text) is None:
            return modified
    return None


def proposals(tok, q, native, donor_rows, aliases):
    student = line_index(tok,native["tokens"])
    known = set()
    student_facts = []
    for line in student:
        for equation,offset in line["anchors"]:
            known.add(equation)
            student_facts.append((equation,offset,set(known)))
    found = {}
    for role,row in donor_rows.items():
        blocks = line_index(tok,row["tokens"])
        for j,right in enumerate(blocks[:-1]):
            if not right["equations"] or ANSWER.search(right["text"]):
                continue
            donor_start = right["token_end"]
            for equation,offset,seen in student_facts:
                shared = [equation] if equation in right["equations"] else []
                if not shared or offset+3 >= previous.CAP:
                    continue
                for stop in blocks[j+1:j+3]:
                    donor_stop = stop["token_end"]
                    length = donor_stop-donor_start
                    if not 3 <= length <= MAX_BLOCK or offset+length >= previous.CAP:
                        continue
                    tokens = row["tokens"][donor_start:donor_stop]
                    text = tok.decode(tokens,skip_special_tokens=False)
                    claims = {e for line in text.splitlines() for e in equations(line)}
                    unique = sorted(claims-seen)
                    if not unique or ANSWER.search(text) or set(tokens).intersection(previous.bench.STOPS):
                        continue
                    if set(tokens+native["tokens"][:offset]).intersection(aliases[role]):
                        continue
                    if native["tokens"][offset:offset+length] == tokens:
                        continue
                    control = corrupted(tok,tokens,text)
                    if control is None:
                        continue
                    ident = (offset,tuple(tokens))
                    item = found.setdefault(ident,{"offset":offset,"donor_roles":[],"donor_block":tokens,
                                                  "corrupted_block":control,"donor_text":text,"shared":shared,
                                                  "new_equations":unique,"force_length":length})
                    item["donor_roles"].append(role)
    order = sorted(found.values(),key=lambda p:(-len(p["donor_roles"]),len(p["new_equations"])<2,
                                                 p["offset"],p["force_length"],p["donor_block"]))
    return order[:MAX_PROPOSALS]


def freeze():
    if LOCK.exists():
        spec = BENCH.read(LOCK)
        for file,digest in spec["pins"].items():
            verify(Path(file),digest)
        return spec
    last = previous.freeze()
    last_fit = BENCH.read(previous.FIT)
    verify(previous.LOCK,last_fit["protocol_sha256"])
    prior_path = previous.WORK/"discovery.json"
    verify(prior_path,last_fit["discovery_sha256"])
    raw = BENCH.read(prior_path)["cases"]
    donors = {role:action.scores_by_id(last,role) for role in ("math31","think")}
    tok = Tokenizer.from_file(str(Path(last["models"]["student"]["path"])/"tokenizer.json"))
    supports = []
    for q in last["support"]:
        info = raw[q["id"]]
        native = info.get("native")
        if native is None or native["strict"] or not info["teacher_strict"]:
            continue
        teacher = {role:donors[role][q["id"]] for role in info["teacher_strict"]}
        proposed = proposals(tok,q,native,teacher,last["alias_ids"])
        supports.append({"case":q,"archived_student":native,"proposals":proposed})
    config = {"pins":{str(p):sha(p) for p in (Path(__file__), Path(action.__file__),Path(previous.__file__),
                    previous.FIT,previous.LOCK,prior_path,*[previous.path_for("support",role,0) for role in donors])},
              "supports":supports,"cap":last["cap"],"stops":last["stops"],"max_proposals":MAX_PROPOSALS,
              "max_block":MAX_BLOCK,"max_changed_readout_rows":MAX_CHANGED_ROWS,
              "row_relative_limit":ROWS_RELATIVE_LIMIT,"student_competition_max_gap":8.0,
              "holdout_count":len(last["holdout"]),
              "semantic_alignment":"Exact evaluated rational operation and operands/result shared in both native traces. "
                  "Force the next native teacher block with at least one verified new calculation, no answer declaration or EOS. "
                  "Negative controls replay the same count of native actions and a length-matched donor block whose modified digit "
                  "breaks a verified equation. Teacher block must strictly solve while both controls fail. Release all arms immediately "
                  "after their bounded blocks and use identical cap. Fit only competitive non-native actions, "
                  "guard historical code and previous successful arithmetic, then open unchanged heldout only after physical fit."}
    REPORT.mkdir(parents=True,exist_ok=True)
    WORK.mkdir(parents=True,exist_ok=True,mode=0o700)
    write_json(LOCK,config)
    print([(x["case"]["id"],len(x["proposals"])) for x in supports],flush=True)
    return config


def branch_rollout(step,tok,case,plan,state,prefix,forced,capture=False):
    cache = deepcopy(state.past_key_values)
    start_hidden = step.hidden
    generated = list(prefix)
    frames,actions = [],[]
    for instruction in forced:
        score = state.logits[0,-1]
        natural = int(score.argmax())
        actions.append({"offset":len(generated),"token":instruction,"native":natural,
                        "gap":float(score.max()-score[instruction])})
        if capture:
            frames.append(step.frame(state,instruction))
        generated.append(instruction)
        if instruction in plan["stops"]:
            break
        state = step([instruction],cache)
        cache = state.past_key_values
    while generated[-1] not in plan["stops"] and len(generated)<plan["cap"]:
        best = int(state.logits[0,-1].argmax())
        generated.append(best)
        if capture:
            frames.append(step.frame(state,best))
        if best in plan["stops"] or len(generated)==plan["cap"]:
            break
        state = step([best],cache)
        cache = state.past_key_values
    step.hidden = start_hidden
    return previous.score(tok,case,generated),actions,frames


def traces_path(gpu):
    return WORK/f"experiment_gpu{gpu}.json"


def states_path(gpu):
    return WORK/f"frames_gpu{gpu}.pt"


@torch.inference_mode()
def probe(config,gpu):
    if traces_path(gpu).exists():
        raw = BENCH.read(traces_path(gpu))
        verify(LOCK,raw["protocol_sha256"])
        verify(states_path(gpu),raw["frames_sha256"])
        return
    last = previous.freeze()
    net,tok = previous.open_role(last,"student",torch.device(f"cuda:{gpu}"))
    witness, reports = {},{}
    with action.steppable(net) as step:
        for support in config["supports"][gpu-3::2]:
            q = support["case"]
            key = q["id"]
            native = support["archived_student"]
            reports[key] = {"branches":[],"archived_native":native}
            if not support["proposals"]:
                continue
            groups = {}
            for p in support["proposals"]:
                groups.setdefault(p["offset"],[]).append(p)
            state = step(q["input_ids"])
            prefix,past = [],[]
            for i, expected in enumerate(native["tokens"][:max(groups)+1]):
                actual = int(state.logits[0,-1].argmax())
                if actual != expected:
                    reports[key]["prefix_divergence"] = {"offset":i,"archived":expected,"observed":actual}
                    break
                for branch in groups.get(i,[]):
                    count = branch["force_length"]
                    original,native_actions,_ = branch_rollout(step,tok,q,config,state,prefix,
                                                               native["tokens"][i:i+count])
                    donor,observed,frames = branch_rollout(step,tok,q,config,state,prefix,branch["donor_block"],True)
                    control,_,_ = branch_rollout(step,tok,q,config,state,prefix,branch["corrupted_block"])
                    changed = [r for r in observed if r["token"]!=r["native"]]
                    native_exact = original==native and all(r["token"]==r["native"] for r in native_actions)
                    causal = donor["strict"] and not(original["strict"] or control["strict"]) and native_exact
                    competitive = (bool(changed) and max(r["gap"] for r in changed)<=config["student_competition_max_gap"]
                                   and len({r["token"] for r in changed})<=config["max_changed_readout_rows"])
                    trial = {"proposal":branch,"native":original,"donor":donor,"wrong_equation":control,
                             "native_exact":native_exact,"teacher_specific_strict":causal,"fit_competitive":competitive,
                             "required_actions":changed}
                    reports[key]["branches"].append(trial)
                    print(gpu,key,i,count,"strict",donor["strict"],"numeric",donor["correct"],"control",control["strict"],
                          "native_exact",native_exact,"competitive",competitive,flush=True)
                    if causal and competitive and key not in witness:
                        witness[key] = {"trial":trial,"frames":past+frames}
                if i>=max(groups):
                    break
                past.append(step.frame(state,expected))
                prefix.append(expected)
                state = step([expected],state.past_key_values)
    torch.save(witness,states_path(gpu))
    write_json(traces_path(gpu),{"protocol_sha256":sha(LOCK),"frames_sha256":sha(states_path(gpu)),"gpu":gpu,"cases":reports})


@torch.inference_mode()
def fit(config,gpu):
    if FIT.exists():
        verify(LOCK,BENCH.read(FIT)["protocol_sha256"])
        return
    rows,witness = [],{}
    receipt = {"protocol_sha256":sha(LOCK),"outcome":"no teacher-specific strict competitive release","gpu":gpu,
               "holdout_opened":False,"raw_sha256":{}}
    for device in (3,4):
        path = traces_path(device)
        raw = BENCH.read(path)
        verify(LOCK,raw["protocol_sha256"])
        verify(states_path(device),raw["frames_sha256"])
        witness.update(torch.load(states_path(device),weights_only=True))
        receipt["raw_sha256"][str(path)] = sha(path)
        rows.extend(raw["cases"].values())
    branches = [b for q in rows for b in q["branches"]]
    receipt["scores"] = {"questions":len(rows),"branches":len(branches),
        "student_exact":sum(b["native_exact"] for b in branches),"teacher_specific_strict":sum(b["teacher_specific_strict"] for b in branches),
        **{role:{"strict":sum(b[role]["strict"] for b in branches),"parsed":sum(b[role]["correct"] for b in branches),
                  "eos":sum(b[role]["terminal"] is not None for b in branches)} for role in ("native","donor","wrong_equation")}}
    receipt["witness_ids"] = list(witness)
    if not witness:
        write_json(FIT,receipt)
        print(receipt["scores"],flush=True)
        return
    last = previous.freeze()
    device = torch.device(f"cuda:{gpu}")
    net,tok = previous.open_role(last,"student",device)
    edited = torch.tensor(sorted({x["token"] for h in witness.values() for x in h["trial"]["required_actions"]}))
    if len(edited)>config["max_changed_readout_rows"]:
        receipt["outcome"] = "positive strict branches exceed joint editable row budget"
        write_json(FIT,receipt)
        return
    fit_config = previous.CONFIG | {"row_relative_limit":config["row_relative_limit"]}
    frames = []
    for key,b in witness.items():
        changed = {x["offset"] for x in b["trial"]["required_actions"]}
        frames.extend(action.frame_for(key,"fork" if i in changed else "witness",i,x,edited,fit_config)
                      for i,x in enumerate(b["frames"]))
    success = action.scores_by_id(last,"student")
    with action.steppable(net) as step:
        for q in last["support"]:
            if not success[q["id"]]["strict"]:
                continue
            actual,_,stored = action.greedy_trace(step,tok,q,last,capture=True)
            if actual["strict"]:
                frames.extend(action.frame_for(q["id"],"guard",i,x,edited,fit_config) for i,x in enumerate(stored))
    receipt["code_guards"] = []
    for q in last["code_guards"]:
        guards = previous.solver.capture(net,tok,{"cap":768,"stops":last["stops"]},fit_config,q,None,edited.to(device))
        if guards:
            frames.extend(guards)
            receipt["code_guards"].append(q["id"])
    if len(receipt["code_guards"])!=len(last["code_guards"]):
        receipt["outcome"] = "at least one original code guard failed to reproduce before fit"
        write_json(FIT,receipt)
        return
    try:
        weights,passes = previous.solver.fit_frames(frames,net.lm_head.weight[edited].detach(),edited.to(device),fit_config)
    except ValueError as error:
        receipt["outcome"] = str(error)
        write_json(FIT,receipt)
        return
    receipt.update(outcome="physical candidate",passes=passes)
    with patch.multiple(action,REPORT=REPORT,WORK=WORK,DISCOVERY_RAW=LOCK), patch.object(previous,"LOCK",LOCK):
        action.physical_write(last,net,edited,weights,receipt)
    receipt["candidate_sha256"] = sha(CANDIDATE)
    write_json(FIT,receipt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("freeze","probe","fit","holdout"))
    parser.add_argument("--gpu",type=int,choices=(3,4))
    args = parser.parse_args()
    config = freeze()
    if args.mode=="freeze":
        return
    if args.gpu is None:
        parser.error("GPU mode requires --gpu")
    with previous.device_lease(args.gpu):
        if args.mode=="probe":
            probe(config,args.gpu)
        elif args.mode=="fit":
            fit(config,args.gpu)
        else:
            artifact = BENCH.read(FIT)
            verify(LOCK,artifact["protocol_sha256"])
            verify(CANDIDATE,artifact["candidate_sha256"])
            last = previous.freeze()
            with patch.multiple(previous,FIT=FIT,CANDIDATE=CANDIDATE,LOCK=LOCK,WORK=WORK):
                previous.evaluate(last,"student","holdout",args.gpu)
                previous.evaluate(last,"candidate","holdout",args.gpu)


if __name__ == "__main__":
    main()
