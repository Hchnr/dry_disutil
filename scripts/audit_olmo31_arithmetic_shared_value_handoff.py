"""Verify complementary continuation on an actual shared intermediate arithmetic state."""

import argparse
import re
from collections import Counter
from pathlib import Path

from tokenizers import Tokenizer

from drydistill.olmo_prefix_splice import Splice
from scripts import audit_olmo31_arithmetic_candidate_state as arithmetic
from scripts import olmo31_arithmetic_shared_value_cases as author
from scripts.ifeval_run import sha, verify, write_json

handoff=arithmetic.handoff
READ,PRIVATE=arithmetic.READ,arithmetic.PRIVATE
REPORT=arithmetic.REPORT.with_name("arithmetic_shared_value_handoff")
WORK=arithmetic.WORK.with_name("arithmetic_shared_value_handoff")
LOCK,CASES,MATCH=REPORT/"protocol.json",WORK/"cases.json",REPORT/"cohorts.json"
SELECTED=WORK/"selected.json"
GROUP,ROLES=arithmetic.GROUP,arithmetic.ROLES
MATH,CODE=ROLES
NUM=r"(?:\d{1,3}(?:,\d{3})+|\d{1,6})"
MULT=r"(?:\\times|\\cdot|\*|×|·|x\b|times\b|multiplied\s+by\b)"
VERB=r"(?:=|equals\b|is\b|makes\b|gives\b|produces\b|results\s+in\b)"
EQUATION=re.compile(rf"(?<![\d.])(?P<a>{NUM})\s*{MULT}\s*(?P<b>{NUM})\s*{VERB}\s*(?P<c>{NUM})(?!\d|\.\d)",re.IGNORECASE)
STOP_AFTER=1536


def freeze():
    if LOCK.exists():
        p=READ(LOCK)
        verify(CASES,p["cases_sha256"])
        for f,digest in p["pins"].items():
            verify(f,digest)
        return p
    source=handoff.freeze()
    tok={r:Tokenizer.from_file(str(Path(source["models"][r]["path"])/"tokenizer.json")) for r in ROLES}
    past=arithmetic.read_exclusion()
    past.update(tuple(q["input_ids"]) for seq in READ(arithmetic.CASES).values() for q in seq)
    cases={}
    for split in ("dev","confirm"):
        rows=author.rows(split)
        for q in rows:
            if handoff.probe.safety.outside_scope(q["question"]):
                raise ValueError(f"Nonordinary arithmetic in {q['id']}")
            q["prompt"]=("Solve the following math problem step by step. Give the exact final value on "
                         f"a separate line headed Answer:.\n\n{q['question']}\n")
            q["input_ids"]=ids=tok[MATH].encode(q["prompt"],add_special_tokens=False).ids
            if tok[CODE].encode(q["prompt"],add_special_tokens=False).ids!=ids or tuple(ids) in past:
                raise ValueError(f"Prior task duplication or inconsistent tokenizer in {q['id']}")
            past.add(tuple(ids))
        cases[split]=sorted(rows,key=lambda q:handoff.order("subtotal-handoff-v1/"+q["id"]))
    REPORT.mkdir(exist_ok=True,parents=True)
    WORK.mkdir(exist_ok=True,parents=True,mode=0o700)
    PRIVATE(CASES,cases)
    pins=(Path(__file__),Path(author.__file__),Path(arithmetic.__file__),Path(handoff.__file__),handoff.LOCK,
          handoff.archive.old.CASES, handoff.CASES, arithmetic.CASES, arithmetic.earlier.CASES,
          Path("src/drydistill/olmo_prefix_splice.py"),Path("src/drydistill/olmo_fixed_shape_decode.py"),
          Path("src/drydistill/olmo_decode.py"))
    p={k:source[k] for k in ("models","parameters","stops","batch","archive_limits")}
    p.update(pins={str(f):sha(f) for f in pins},cases_sha256=sha(CASES),counts={s:len(r) for s,r in cases.items()},
             scope="Natural arithmetic from independent new facts, with paired requests that share a common "
                   "certified multiplication result that is neither final answer. No prior held observations "
                   "are used to choose cases or fit. Original formats, natural EOS and answer checks are fixed.",
             development="Compare actual Math3.1 and Code3.1 native continuations. Both must naturally reach "
                         "the common result before a final answer label. The Math3.1 original should fail strict. "
                         "Prioritize a matched peer with the same subtotal where Math3.1 is strictly correct. "
                         "Prefill Code3.1 with the exact organically emitted Math3.1 history through the subtotal "
                         "and continue with no further intervention. Code3.1 need not pass on its own opening.",
             action="Use the first true native divergence after the shared history, only if within 16 tokens "
                    "and the Code3.1 alternate is a non-number non-EOS action. Use one token with original "
                    "recipient native state, a distinct lexical class/dose foil within 0.75 logit among native "
                    "top 64, and the same alternate on the paired Math3.1 history the same offset beyond its "
                    "own identical certified quantity. Require literal prefix and native-first reproduction.",
             physical_gate="At least three strict single-action recoveries across at least two families, "
                           "with matching dose foil failures and the alternate action preserving strict correctness "
                           "when different from the original next token on the same-quantity negative controls. Only "
                           "then fit a small real BF16 same-parameter checkpoint and compare complete independent "
                           "generation and matched reverse on the untouched confirmation plus complete teachers.")
    write_json(LOCK,p)
    print(p["counts"],sha(LOCK),flush=True)
    return p


def packet(role,arm,p,data=None,bound=None):
    proof=REPORT/f"{role}_{arm}.json"
    raw=WORK/f"{role}_{arm}.json"
    if data is not None:
        PRIVATE(raw,data)
        committed={"lock":sha(LOCK),"model":p["models"][role],"path":str(raw),"sha256":sha(raw)}
        if bound is not None:
            committed["bound"]={"file":str(bound),"sha256":sha(bound)}
        write_json(proof,committed)
        return data
    record=READ(proof)
    verify(LOCK,record["lock"])
    verify(record["path"],record["sha256"])
    if kind:=record.get("bound"):
        verify(kind["file"],kind["sha256"])
    if bound is not None and record["bound"]["file"]!=str(bound):
        raise ValueError("Unexpected phase-level proof")
    if record["model"]!=p["models"][role]:
        raise ValueError("Unexpected physical model")
    return READ(record["path"])


def native(role,device):
    p=freeze()
    cases=READ(CASES)["dev"]
    model,tok=handoff.open_model(role,device,p)
    handoff.check_tokenizer(tok,cases)
    combined={}
    for k in range(0,len(cases),p["batch"]):
        arm=f"native_{k:02d}"
        if (REPORT/f"{role}_{arm}.json").exists():
            out=packet(role,arm,p)
        else:
            out=handoff.generation(model,tok,GROUP,cases[k:k+p["batch"]],p)
            packet(role,arm,p,out)
        combined.update(out)
    if combined.keys()!={q["id"] for q in cases}:
        raise ValueError("Incomplete natural trajectory inventory")
    packet(role,"native",p,combined)


def witnessed(q,text):
    normalized=text.replace("$"," ").replace("\\(", "  ").replace("\\)", "  ")
    for m in EQUATION.finditer(normalized):
        a,b,c=(int(m[k].replace(",","")) for k in ("a","b","c"))
        if sorted((a,b))==sorted(q["factors"]) and c==q["common"]:
            return m
    return None


def state(q,trace,tok):
    tokens=trace["tokens"][:STOP_AFTER]
    text=tok.decode(tokens,skip_special_tokens=False)
    match=witnessed(q,text)
    if match is None:
        return None
    lo,hi=1,len(tokens)
    while lo<hi:
        mid=(lo+hi)//2
        if len(tok.decode(tokens[:mid],skip_special_tokens=False))>=match.end():
            hi=mid
        else:
            lo=mid+1
    prefix=tokens[:lo]
    truncated=tok.decode(prefix,skip_special_tokens=False)
    if witnessed(q,truncated) is None or handoff.grade(q,GROUP,truncated,"length")["explicit_answer"] is not None:
        return None
    return {"tokens":prefix,"equation":match.group(0),"position":lo}


def match():
    p=freeze()
    if MATCH.exists():
        saved=READ(MATCH)
        verify(LOCK,saved["lock"])
        verify(SELECTED,saved["selected_sha256"])
        for f,v in saved["origins"].items():
            verify(f,v)
        return READ(SELECTED)
    cases=READ(CASES)["dev"]
    natural={r:packet(r,"native",p) for r in ROLES}
    origins={str(REPORT/f"{r}_native.json"):sha(REPORT/f"{r}_native.json") for r in ROLES}
    tok={r:Tokenizer.from_file(str(Path(p["models"][r]["path"])/"tokenizer.json")) for r in ROLES}
    inventory={}
    for q in cases:
        key=q["id"]
        outcomes={r:val[key] for r,val in natural.items()}
        info={r:state(q,outcomes[r],tok[r]) for r in ROLES}
        inventory[key]={"case":q,"outcomes":outcomes,"state":info}
    report={"native":{},"selection":{}}
    for r in ROLES:
        base=natural[r]
        report["native"][r]={"strict":sum(q["strict"] for q in base.values()),
                             "raw":sum(q["raw_correct"] for q in base.values()),
                             "eos":sum(q["finish"]=="eos" for q in base.values()),
                             "subtotal":sum(q["state"][r] is not None for q in inventory.values())}
    first,pairs=[],[]
    for row in inventory.values():
        if not all(row["state"].values()) or row["outcomes"][MATH]["strict"]:
            continue
        pair=inventory[row["case"]["peer"]]
        strict=pair["outcomes"][MATH]["strict"] and all(pair["state"].values())
        (pairs if strict else first).append((row,pair if strict else None))
    pairs.sort(key=lambda x:handoff.order("paired-shared-value/"+x[0]["case"]["id"]))
    chosen, families=[],set()
    for pair in pairs:
        family=pair[0]["case"]["family"]
        if family not in families:
            families.add(family)
            chosen.append(pair)
    for pair in pairs:
        if len(chosen)==6:
            break
        if pair not in chosen:
            chosen.append(pair)
    first.sort(key=lambda x:handoff.order("unpaired-shared-value/"+x[0]["case"]["id"]))
    chosen += first[:max(0,4-len(chosen))]
    rows=[{"target":row,"peer":peer} for row,peer in chosen]
    status=Counter((all(q["state"].values()),q["outcomes"][MATH]["strict"]) for q in inventory.values())
    report["selection"]={"shared_subtotal":sum(all(q["state"].values()) for q in inventory.values()),
                         "shared_subtotal_math_fails":status[(True,False)],
                         "available_protected_pairs":len(pairs),"enrolled":len(rows),
                         "by_case":{i:{"certified_subtotal":{r:(v["position"] if v else None)
                                                            for r,v in q["state"].items()},
                                       "math_strict":q["outcomes"][MATH]["strict"],
                                       "code_strict":q["outcomes"][CODE]["strict"]}
                                    for i,q in inventory.items()}}
    PRIVATE(SELECTED,rows)
    write_json(MATCH,{"lock":sha(LOCK),"origins":origins,"selected_sha256":sha(SELECTED), **report})
    print({k:v for k,v in report["selection"].items() if k!="by_case"},report["native"],flush=True)
    return rows


def hand_over(device):
    p=freeze()
    group=match()
    targets={row["target"]["case"]["id"]:row["target"] for row in group}
    if not targets:
        packet(CODE,"handoff",p,{},MATCH)
        return
    data=READ(CASES)["dev"]
    net,tok=handoff.open_model(CODE,device,p)
    handoff.check_tokenizer(tok,data)
    captured={}
    for k in range(0,len(data),p["batch"]):
        block=data[k:k+p["batch"]]
        active={q["id"]:targets[q["id"]] for q in block if q["id"] in targets}
        if not active:
            continue
        arm=f"handoff_{k:02d}"
        if (REPORT/f"{CODE}_{arm}.json").exists():
            outcomes=packet(CODE,arm,p,bound=MATCH)
        else:
            specs={q["id"]:Splice() for q in block}
            for key,row in active.items():
                prefix=row["state"][MATH]["tokens"]
                specs[key]=Splice((),row["outcomes"][CODE]["tokens"][0],tuple(prefix))
            raw=handoff.generation(net,tok,GROUP,block,p,specs)
            outcomes={i:raw[i] for i in active}
            packet(CODE,arm,p,outcomes,MATCH)
        for key,row in active.items():
            prefix=row["state"][MATH]["tokens"]
            if outcomes[key]["applied"]!=prefix or outcomes[key]["tokens"][:len(prefix)]!=prefix:
                raise ValueError("Exact shared-quantity history was not physically reproduced")
        captured.update(outcomes)
    packet(CODE,"handoff",p,captured,MATCH)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action",choices=("freeze","native","match","handoff"))
    cli.add_argument("--role",choices=ROLES)
    cli.add_argument("--device",default="cuda:0")
    args=cli.parse_args()
    if args.action=="freeze":
        freeze()
    elif args.action=="native":
        native(args.role,args.device)
    elif args.action=="match":
        match()
    else:
        hand_over(args.device)
