"""Test exact numeric transport on a student's own unforced quotient prefix."""

import argparse
from collections import Counter
from copy import deepcopy
from fractions import Fraction
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
import re

import torch
from tokenizers import Tokenizer

from scripts import olmo3_matched_arithmetic_plan_action as old
from scripts import olmo3_phase_arithmetic_memo as memo
from scripts.ifeval_run import sha, verify, write_json

TRIAL, BENCH, PROOF = memo.PREVIOUS, memo.BENCH, memo.proof
REPORT = TRIAL.REPORT / "native_quotient_transport"
WORK = TRIAL.WORK / REPORT.name
LOCK = REPORT / "protocol.json"
OUT = REPORT / "outcome.json"
CAP, QUOTA, MAX_BLOCK, MAX_FORKS = 384, 12, 5, 2
# Fractions in a numerator or denominator require explicit parentheses in the plain layout.
NUM = r"[-+]?\$?(?:[0-9]+(?:,[0-9]{3})*(?:\.[0-9]+)?|\.[0-9]+)"
VALUE = rf"{NUM}(?:\s*/\s*[0-9]+)?"
QUOTIENT = re.compile(rf"(?<![\d./])(?P<a>{NUM})\s*(?:÷|/|\\div\b|\bdivided by\b)\s*(?P<b>{NUM})(?:\s*(?:=|\bis\b)\s*(?P<c>{VALUE}))?",re.I)
TEX = re.compile(rf"\\(?:tfrac|dfrac|frac)\s*\{{\s*(?P<a>{NUM})\s*\}}\s*\{{\s*(?P<b>{NUM})\s*\}}(?:[\s$]*(?:=|\bis\b)\s*(?P<c>{VALUE}))?",re.I)
PROMPT = ("Solve this word problem with a brief calculation. Write the exact final value on its own line "
          "as Answer: <number>, then stop.\n\n")


def qhash(key):
    return sha256(f"drydistill/native-quotient-v1/{key}".encode()).digest()


def rational(text):
    return Fraction(re.sub(r"[\s$,]","",text))


def events(text):
    found = []
    for match in sorted([*QUOTIENT.finditer(text),*TEX.finditer(text)],key=lambda x:x.start()):
        try:
            a,b=(rational(match[k]) for k in ("a","b"))
            c=rational(match["c"]) if match["c"] is not None else None
        except (ValueError,ZeroDivisionError):
            continue
        if not a or not b:
            continue
        found.append({"a":str(a),"b":str(b),"c":None if c is None else str(c),
                      "a_span":match.span("a"),"b_span":match.span("b"),
                      "c_span":None if c is None else match.span("c"),"rendered":match[0]})
    return found


def freeze():
    if LOCK.exists():
        config=BENCH.read(LOCK)
        for p,digest in config["pins"].items():
            verify(Path(p),digest)
        return config
    receiver=BENCH.read(BENCH.JOINT)
    tok_path=Path(receiver["path"])/"tokenizer.json"
    verify(tok_path,receiver["files"]["tokenizer.json"])
    tok=Tokenizer.from_file(str(tok_path))
    base=BENCH.read(TRIAL.LOCK)
    phase=BENCH.read(memo.LOCK)
    plan=old.reopen()
    literal_lock=TRIAL.REPORT/"literal_arithmetic_plan_action"/"protocol.json"
    literal=BENCH.read(literal_lock)
    earlier_eval=BENCH.read(old.rank.LOCK)
    already=base["support"]+[x["case"] for x in phase["supports"]]+plan["archive_support"]+literal["archive_support"]+earlier_eval["math_eval"]
    off_limits={BENCH.gsm.rate.diag.words(q["question"]) for q in already}
    raw=BENCH.read(memo.SOURCE)
    verify(memo.ARCHIVE,raw["protocol_sha256"])
    sources={x["id"]:x for x in raw["rows"] if x["strict"] and x["finish"]=="eos"}
    eligible=[]
    for q in BENCH.read(memo.ARCHIVE)["cases"]:
        result=sources.get(q["id"])
        if result is None or str(result["answer"])!=q["gold"] or BENCH.gsm.rate.diag.words(q["question"]) in off_limits:
            continue
        relations={}
        for x in events(result["text"]):
            a,b=Fraction(x["a"]),Fraction(x["b"])
            if x["c"] is None or a<4 or b<2 or Fraction(x["c"])!=a/b:
                continue
            key=(x["a"],x["b"],x["c"])
            relations.setdefault(key,{"a":key[0],"b":key[1],"c":key[2],"witness":x["rendered"],"intermediate":key[2]!=q["gold"]})
        if not relations:
            continue
        case={k:q[k] for k in ("id","question","gold","author_row_index")}
        prompt=PROMPT+q["question"].strip()+"\n\nSolution:\n"
        case.update(prompt=prompt,input_ids=tok.encode(prompt,add_special_tokens=False).ids,
                    relations=list(relations.values()),has_intermediate=any(v["intermediate"] for v in relations.values()))
        eligible.append(case)
    selected=sorted(eligible,key=lambda x:(not x["has_intermediate"],qhash(x["id"])))[:QUOTA]
    if len(selected)<8:
        raise ValueError(f"Only {len(selected)} disjoint verified quotient supports")
    deps=(Path(__file__),Path(old.__file__),Path(PROOF.__file__),Path(TRIAL.__file__),BENCH.JOINT,tok_path,memo.ARCHIVE,
          memo.SOURCE,memo.LOCK,old.LOCK,literal_lock,TRIAL.LOCK,old.rank.LOCK)
    config={"pins":{str(p):sha(p) for p in deps},"receiver":receiver,"cases":selected,"cap":CAP,"stops":base["stops"],
            "max_numeric_dose":MAX_BLOCK,"max_forks_per_case":MAX_FORKS,"max_competitive_gap":8.0,"selection":{"max_rank":8},
            "required_distinct_strict_releases":2,"independent_opened":False,"fixed_56_opened":False,"fixed_48_32_opened":False,
            "scope":"One frozen archive run, no new source model inference. Discover the first naturally mismatched numeric field "
                    "on an independently teacher-verified quotient inside the recipient's raw unforced mathematical derivation. "
                    "Prefer interior RHS candidates with identical dividend and divisor; otherwise an unambiguous source divisor on "
                    "the same dividend and an existing locally valid recipient equation. Preserve exact token windows and equal-length native, source, and wrong numeric controls. "
                    "No formal final answer field or stop is ever forced. Require exact same-card native replay and a source-only "
                    "strict completion before talking about writeback. No independent set in this script."}
    REPORT.mkdir(parents=True,exist_ok=True)
    WORK.mkdir(parents=True,exist_ok=True,mode=0o700)
    write_json(LOCK,config)
    print("frozen verified quotient cases",len(selected),sum(x["has_intermediate"] for x in selected),sha(LOCK),flush=True)
    return config


def exact_tokens(tok,tokens,span):
    starts={len(tok.decode(tokens[:i],skip_special_tokens=False)):i for i in range(len(tokens)+1)}
    return tuple(starts[s] for s in span) if all(x in starts for x in span) else None


def canonical(value,style):
    numbers=Fraction(value)
    if numbers.denominator!=1 and ("." in style):
        for digits in range(1,7):
            rendered=f"{float(numbers):.{digits}f}"
            if Fraction(rendered)==numbers:
                return rendered
    return str(numbers)


def encode(tok,text):
    return tok.encode(text,add_special_tokens=False).ids


def proposals(tok,q,native):
    tokens=native["tokens"]
    text=tok.decode(tokens,skip_special_tokens=False)
    syntax=list(TRIAL.MATH.DECLARATION.finditer(text))
    boundary=syntax[0].start() if syntax else len(text)
    variants={}
    for relation in q["relations"]:
        variants.setdefault(relation["a"],[]).append(relation)
    options=[]
    for e in events(text):
        same=variants.get(e["a"],[])
        if not same:
            continue
        aligned=[r for r in same if r["b"]==e["b"] and r["intermediate"] and e["c"] is not None and r["c"]!=e["c"]]
        if aligned:
            requests=[("c",r["c"],r,"verified_quotient") for r in aligned]
        elif (len(same)==1 and same[0]["b"]!=e["b"] and e["c"] is not None
              and Fraction(e["a"])/Fraction(e["b"])==Fraction(e["c"])):
            requests=[("b",same[0]["b"],same[0],"verified_divisor")]
        else:
            continue
        for field,value,relation,kind in requests:
            span=e[field+"_span"]
            if span is None or span[1]>=boundary:
                continue
            window=exact_tokens(tok,tokens,span)
            if window is None:
                continue
            start,end=window
            actual=tokens[start:end]
            n=end-start
            if not 1<=n<=MAX_BLOCK or end+12>CAP:
                continue
            style=text[span[0]:span[1]]
            formatting="$" if style.startswith("$") else ""
            rhs=formatting+canonical(value,style)
            true=encode(tok,rhs)
            if len(true)!=n or true==actual or set(true)&set(BENCH.STOPS):
                continue
            # Select a nearby but mathematically different field with identical token count.
            # Neither true field nor foil injects a full final answer.
            for shift in (1,-1,2,-2,3,-3,4,-4):
                numeric=Fraction(value)+shift
                if numeric<=0 or str(numeric) in {q["gold"],e[field],value}:
                    continue
                rendered=formatting+canonical(str(numeric),style)
                wrong=encode(tok,rendered)
                if (len(wrong)==n and wrong not in (true,actual) and set(wrong).isdisjoint(BENCH.STOPS)
                    and re.sub(r"[0-9]","#",rendered)==re.sub(r"[0-9]","#",rhs)):
                    options.append({"offset":start,"force_length":n,"kind":kind,"native_block":actual,"donor_block":true,
                                    "foil_block":wrong,"native_text":style,"teacher_text":rhs,"foil_text":rendered,
                                    "student_equation":e["rendered"],"teacher_equation":relation["witness"]})
                    break
    result={}
    for item in sorted(options,key=lambda x:(x["kind"]!="verified_quotient",x["offset"],x["force_length"])):
        result.setdefault((item["offset"],tuple(item["donor_block"])),item)
    return list(result.values())[:MAX_FORKS]


@torch.inference_mode()
def probe(plan,gpu):
    out=WORK/f"native_gpu{gpu}.json"
    if out.exists():
        verify(LOCK,BENCH.read(out)["protocol_sha256"])
        return
    net,tok=TRIAL.open_role({"models":{"student":plan["receiver"]}},"student",torch.device(f"cuda:{gpu}"))
    rows=[]
    with PROOF.action.steppable(net) as step:
        for q in plan["cases"][gpu-3::2]:
            native,_,_=PROOF.action.greedy_trace(step,tok,q,plan)
            text=tok.decode(native["tokens"],skip_special_tokens=False)
            relations=events(text)
            options=[] if native["strict"] else proposals(tok,q,native)
            record={"id":q["id"],"native":native,"observed_divisions":relations,"options":options,"branches":[]}
            rows.append(record)
            if options:
                wanted={x["offset"] for x in options}; max_offset=max(wanted)
                snapshots={}; current=step(q["input_ids"])
                for offset in range(max_offset+1):
                    actual=int(current.logits[0,-1].argmax())
                    if actual!=native["tokens"][offset]:
                        record["divergent_archived_native_prefix"]={"offset":offset,"replay":actual,"native":native["tokens"][offset]}
                        break
                    if offset in wanted:
                        snapshots[offset]=(SimpleNamespace(logits=current.logits,past_key_values=deepcopy(current.past_key_values)),step.hidden)
                    if offset<max_offset:
                        current=step([actual],current.past_key_values)
                for item in options:
                    j=item["offset"]
                    if j not in snapshots:
                        continue
                    state,h=snapshots[j]
                    prefix=native["tokens"][:j]
                    step.hidden=h
                    original,own_actions,_=PROOF.branch_rollout(step,tok,q,plan,state,prefix,item["native_block"])
                    donor,forced,_=PROOF.branch_rollout(step,tok,q,plan,state,prefix,item["donor_block"])
                    foil,_,_=PROOF.branch_rollout(step,tok,q,plan,state,prefix,item["foil_block"])
                    same=original==native and all(a["native"]==a["token"] for a in own_actions)
                    true=same and donor["strict"] and not (original["strict"] or foil["strict"])
                    required=[a for a in forced if a["token"]!=a["native"]]
                    competitive=bool(required) and max(a["gap"] for a in required)<=plan["max_competitive_gap"]
                    record["branches"].append({"plan":item,"native":original,"teacher":donor,"foil":foil,"native_exact":same,
                                               "teacher_only_strict":true,"compete":competitive,"active_actions":required})
            print(gpu,q["id"],"native strict",native["strict"],"division",len(relations),"forks",len(record["branches"]),
                  "teacher only",sum(b["teacher_only_strict"] for b in record["branches"]),flush=True)
    write_json(out,{"protocol_sha256":sha(LOCK),"gpu":gpu,"rows":rows})


def summary(plan):
    records=[]; digests={}
    for gpu in (3,4):
        path=WORK/f"native_gpu{gpu}.json"; value=BENCH.read(path)
        verify(LOCK,value["protocol_sha256"])
        if value["gpu"]!=gpu or [r["id"] for r in value["rows"]]!=[q["id"] for q in plan["cases"][gpu-3::2]]:
            raise ValueError("Frozen quotient assignment changed")
        records.extend(value["rows"]); digests[str(path)]=sha(path)
    branches=[(row["id"],b) for row in records for b in row["branches"]]
    passed=[(key,b) for key,b in branches if b["teacher_only_strict"] and b["compete"]]
    figures={"protocol_sha256":sha(LOCK),"raw_sha256":digests,"cases":len(records),"native_strict":sum(r["native"]["strict"] for r in records),
             "cases_with_division":sum(bool(r["observed_divisions"]) for r in records),
             "cases_with_geometry_qualified_proposal_before_replay":sum(bool(r["options"]) for r in records),
             "branches":len(branches),"native_exact_controls":sum(b["native_exact"] for _,b in branches),
             "strict_by_arm":{kind:sum(b[kind]["strict"] for _,b in branches) for kind in ("native","teacher","foil")},
             "teacher_only_strict":sum(b["teacher_only_strict"] for _,b in branches),
             "accepted_cases":sorted({key for key,_ in passed}),"accepted_fields":dict(Counter(b["plan"]["kind"] for _,b in passed)),
             "writeback_gate":len({key for key,_ in passed})>=plan["required_distinct_strict_releases"],
             "independent_opened":False,"weights_changed":False,
             "per_case":[{"id":x["id"],"native_strict":x["native"]["strict"],"native_numeric":x["native"]["answer"],
                          "native_n":len(x["native"]["tokens"]),"observed_divisions":x["observed_divisions"],"options":x["options"],
                          "forks":[{k:b[k] for k in ("plan","native_exact","teacher_only_strict","compete","active_actions")}
                                   |{r:{k:b[r][k] for k in ("strict","correct","answer","terminal")} for r in ("native","teacher","foil")}
                                   for b in x["branches"]]} for x in records]}
    write_json(OUT,figures)
    print({k:v for k,v in figures.items() if k!="per_case"},flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("freeze","probe","report"))
    parser.add_argument("--gpu",type=int,choices=(3,4))
    args=parser.parse_args(); config=freeze()
    if args.mode=="freeze":
        return
    if args.mode=="report":
        summary(config); return
    if args.gpu is None:
        parser.error("Probe requires --gpu")
    with TRIAL.device_lease(args.gpu):
        probe(config,args.gpu)


if __name__=="__main__":
    main()
