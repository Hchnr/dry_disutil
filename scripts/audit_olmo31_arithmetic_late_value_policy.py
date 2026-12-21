"""Late arithmetic policy at an organically generated exact value."""

import argparse
import re
from pathlib import Path

from tokenizers import Tokenizer

from drydistill.olmo_prefix_splice import Splice
from scripts import audit_olmo31_arithmetic_shared_value_handoff as shared
from scripts import olmo31_arithmetic_late_value_policy_cases as author
from scripts.ifeval_run import sha, verify, write_json

handoff, earlier = shared.handoff, shared.arithmetic.earlier
READ,PRIVATE=shared.READ,shared.PRIVATE
REPORT=shared.REPORT.with_name("arithmetic_late_value_policy")
WORK=shared.WORK.with_name("arithmetic_late_value_policy")
LOCK,CASES=REPORT/"protocol.json",WORK/"cases.json"
MATH,CODE=shared.MATH,shared.CODE
GROUP,ROLES=shared.GROUP,shared.ROLES
TEMPLATE=("Solve the following math problem step by step. Give the exact final value on "
          "a separate line headed Answer:.\n\n{}\n")


def prefix_from_native(q,native,pattern,tok):
    text=tok.decode(native["tokens"],skip_special_tokens=False)
    m=re.search(pattern,text)
    if m is None:
        raise ValueError(f"No development witness {q['id']}")
    lo,hi=1,len(native["tokens"])
    while lo<hi:
        mid=(lo+hi)//2
        if len(tok.decode(native["tokens"][:mid],skip_special_tokens=False))>=m.end():
            hi=mid
        else:
            lo=mid+1
    plan=native["tokens"][:lo]
    cut=tok.decode(plan,skip_special_tokens=False)
    if re.search(pattern,cut) is None or handoff.grade(q,GROUP,cut,"length")["explicit_answer"] is not None:
        raise ValueError(f"Witness was not an unmarked naturally computed exact result {q['id']}")
    return plan,m.group(0)


def freeze():
    if LOCK.exists():
        p=READ(LOCK)
        for f,digest in p["pins"].items():
            verify(f,digest)
        verify(CASES,p["cases_sha256"])
        return p
    source=handoff.freeze()
    toks={r:Tokenizer.from_file(str(Path(source["models"][r]["path"])/"tokenizer.json")) for r in ROLES}
    origins={name:(module,{q["id"]:q for q in READ(module.CASES)["dev"]})
             for name,module in (("shared",shared),("closure",earlier))}
    observed={}
    paths=[Path(__file__),Path(author.__file__),handoff.LOCK,Path(handoff.__file__),
           Path("src/drydistill/olmo_decode.py"),Path("src/drydistill/olmo_fixed_shape_decode.py"),
           Path("src/drydistill/olmo_prefix_splice.py")]
    for name,(mod,_) in origins.items():
        natural=mod.REPORT/"math31_native.json" if name=="shared" else mod.REPORT/"math31_natural.json"
        observed[name]=(mod.packet(MATH,"native",mod.freeze()) if name=="shared"
                        else mod.packet(MATH,"natural",mod.freeze()))
        paths.extend((mod.LOCK,mod.CASES,natural))
    pairs=[]
    for label,origin,key,family,pattern,opposite,answer in author.DEVELOPMENT:
        rows=origins[origin][1]
        raw=observed[origin][key]
        if raw["strict"] or raw["finish"]!="length":
            raise ValueError(f"Prior native development source is not an unclosed trajectory {key}")
        q=rows[key]
        if opposite=="original_peer":
            negative=rows[q["peer"]]
        else:
            stem=q["question"].rsplit(" What ",1)[0]
            negative={"id":f"late-policy-dev/{label}/alternative","question":f"{stem} {opposite}","answer":str(answer)}
            negative["prompt"]=TEMPLATE.format(negative["question"])
            negative["input_ids"]=toks[MATH].encode(negative["prompt"],add_special_tokens=False).ids
        if int(q["answer"])==answer or int(negative["answer"])!=answer:
            raise ValueError("Aligned factual peer must request a different value")
        prefix,witness=prefix_from_native(q,raw,pattern,toks[MATH])
        if any(toks[MATH].id_to_token(i)!=toks[CODE].id_to_token(i) for i in prefix):
            raise ValueError("The actual prefix must be the same text in both tokenizers")
        pairs.append({"id":label,"family":family,"positive":q,"negative":negative,
                      "prefix":prefix,"witness":witness,"old_source":key})
    confirm=author.confirmation()
    ids=set()
    for q in confirm:
        q["prompt"]=TEMPLATE.format(q["question"])
        q["input_ids"]=toks[MATH].encode(q["prompt"],add_special_tokens=False).ids
        if tuple(q["input_ids"]) in ids:
            raise ValueError("Repeated sealed confirmation")
        ids.add(tuple(q["input_ids"]))
    inputs=[e[c] for e in pairs for c in ("positive","negative")]+confirm
    for q in inputs:
        if handoff.probe.safety.outside_scope(q["question"]):
            raise ValueError(f"Nonordinary arithmetic in {q['id']}")
        if toks[CODE].encode(q["prompt"],add_special_tokens=False).ids!=q["input_ids"]:
            raise ValueError("Late-policy input changed tokenizer coordinates")
    if len(pairs)!=4 or len(confirm)!=24:
        raise ValueError("Unexpected development/confirmation inventory")
    REPORT.mkdir(exist_ok=True,parents=True)
    WORK.mkdir(exist_ok=True,parents=True,mode=0o700)
    PRIVATE(CASES,{"dev":pairs,"confirm":confirm})
    p={k:source[k] for k in ("models","parameters","stops","batch","archive_limits")}
    p.update(pins={str(f):sha(f) for f in paths},cases_sha256=sha(CASES),
             scope="Use four already exposed arithmetic development histories with naturally written precise "
                   "final quantities and no explicit final answer yet. Seal a new 24-item confirmation without "
                   "running it. The paired request preserves underlying data and changes the requested result.",
             comparison="Both original Math and original Code run naturally on all eight prompts. Then each "
                        "continues the very same observed Math history on the original and alternative request. "
                        "All source numbers are organic past tokens, not new answer or EOS actions. Require "
                        "same-question exact self replay to verify the historical same-prompt anchor.",
             action_review="Only a strict original Code handoff with an exact replayed Math baseline can supply "
                           "later action windows. The first different nonnumeric non-EOS sequence can be tested "
                           "at 1, 2, 4 and 8 tokens, with matched alternatives where actually admissible. The "
                           "answer digits, even if reachable, must be emitted without forced actions.",
             physical_gate="Require repeated strict effects in at least two different families with a genuine "
                           "same-value negative control and equal-dose lexical foil. A counterfactual negative "
                           "must correctly change the previously written provisional value, and a physical "
                           "proposal then requires a completely independent real-checkpoint confirmation.")
    write_json(LOCK,p)
    print("sealed",len(pairs),len(confirm),"prefix lengths",[len(q["prefix"]) for q in pairs],sha(LOCK),flush=True)
    return p


def packet(role,arm,p,data=None):
    proof=REPORT/f"{role}_{arm}.json"
    raw=WORK/f"{role}_{arm}.json"
    if data is not None:
        PRIVATE(raw,data)
        write_json(proof,{"lock":sha(LOCK),"raw":str(raw),"sha256":sha(raw),"model":p["models"][role]})
        return data
    receipt=READ(proof)
    verify(LOCK,receipt["lock"])
    verify(receipt["raw"],receipt["sha256"])
    if receipt["model"]!=p["models"][role]:
        raise ValueError("Unexpected physical teacher")
    return READ(receipt["raw"])


def native(role,device):
    p=freeze()
    cases=READ(CASES)["dev"]
    data=[q[c] for q in cases for c in ("positive","negative")]
    model,tok=handoff.open_model(role,device,p)
    handoff.check_tokenizer(tok,data)
    answer=handoff.generation(model,tok,GROUP,data,p)
    packet(role,"native",p,answer)


def cross(role,device):
    p=freeze()
    found=packet(role,"native",p)
    cases=READ(CASES)["dev"]
    rows=[q[c] for q in cases for c in ("positive","negative")]
    model,tok=handoff.open_model(role,device,p)
    specs={}
    for row in cases:
        for category in ("positive","negative"):
            key=row[category]["id"]
            specs[key]=Splice((),found[key]["tokens"][0],tuple(row["prefix"]))
    output=handoff.generation(model,tok,GROUP,rows,p,specs)
    for row in cases:
        for category in ("positive","negative"):
            key=row[category]["id"]
            out=output[key]
            if out["applied"]!=row["prefix"] or out["tokens"][:len(row["prefix"])]!=row["prefix"]:
                raise ValueError("Exact naturally written value history did not replay")
    packet(role,"cross",p,output)


def stats(x):
    return {f:x[f] for f in ("strict","correct","raw_correct","finish","explicit_answer")} | {
        "tokens":len(x["tokens"])}


def score():
    p=freeze()
    native_results={r:packet(r,"native",p) for r in ROLES}
    crosses={r:packet(r,"cross",p) for r in ROLES}
    results=[]
    for q in READ(CASES)["dev"]:
        pos,neg=(q[k]["id"] for k in ("positive","negative"))
        native_math=native_results[MATH][pos]
        replay=crosses[MATH][pos]
        exact=all(native_math[k]==replay[k] for k in ("tokens","finish","strict","raw_correct"))
        results.append({"id":q["id"],"family":q["family"],"witness":q["witness"],"prefix":len(q["prefix"]),
                        "positive_answer":q["positive"]["answer"],"negative_answer":q["negative"]["answer"],
                        "positive_math_self_exact":exact,
                        "native":{r:{"positive":stats(n[pos]),"negative":stats(n[neg])} for r,n in native_results.items()},
                        "cross":{r:{"positive":stats(n[pos]),"negative":stats(n[neg])} for r,n in crosses.items()}})
    format_ok=[q for q in results if q["positive_math_self_exact"] and not q["native"][MATH]["positive"]["strict"]]
    dual=[q for q in format_ok if q["cross"][CODE]["positive"]["strict"] and q["cross"][CODE]["negative"]["strict"]]
    doc={"protocol_sha256":sha(LOCK),"results":results,"exact_nonpassing_math":len(format_ok),
         "late_code_rescues":sum(q["cross"][CODE]["positive"]["strict"] for q in format_ok),
         "late_code_rescues_and_changes_value":len(dual)}
    write_json(REPORT/"result.json",doc)
    print(doc,flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action",choices=("freeze","native","cross","score"))
    cli.add_argument("--role",choices=ROLES)
    cli.add_argument("--device",default="cuda:0")
    args=cli.parse_args()
    if args.action=="freeze":
        freeze()
    elif args.action=="native":
        native(args.role,args.device)
    elif args.action=="cross":
        cross(args.role,args.device)
    else:
        score()
