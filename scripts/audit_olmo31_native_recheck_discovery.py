"""Seek new spontaneous same-history arithmetic rechecks without injecting a draft."""

import argparse
import fcntl
from pathlib import Path

import torch

from scripts import audit_olmo31_native_recheck_action as action
from scripts.ifeval_run import sha, verify, write_json

REPORT, WORK = action.REPORT / "native_discovery", action.WORK / "native_discovery"
LOCK = REPORT / "protocol.json"
READ, PRIVATE = action.READ, action.PRIVATE
ANCHOR, DONOR = action.ROLES
NATIVE, GROUP = action.NATIVE, action.GROUP
ARITH = action.arithmetic


def freeze():
    p = action.freeze()
    if LOCK.exists():
        note = READ(LOCK)
        for f,h in note["pins"].items():
            verify(f,h)
        return p
    REPORT.mkdir(parents=True,exist_ok=True)
    WORK.mkdir(parents=True,exist_ok=True,mode=0o700)
    paths = (Path(__file__),Path(action.__file__),action.LOCK,action.CASES,Path(ARITH.__file__))
    note = {"pins":{str(f):sha(f) for f in paths}, "maximum_wrong_position":1450,"max_pairs":6,
            "scope":"Freeze before seeing any freshly authored development outputs. Run intact Math3.1 with the "
                    "already validated code row and intact Code3.1 on the 24 new development questions naturally. "
                    "Find a verified, genuinely emitted first wrong target equation in a Math failure before "
                    "the token bound. Prefer one representative per family where Code passes naturally and "
                    "Math did not write the target equation later. Run both models and both requests from "
                    "the identical complete original wrong equation history. Observe exact equation, explicit "
                    "answer/termination and native A/A. Provisional drafts, numeric interventions and "
                    "the old archive are not used. A transferable natural equation source requires "
                    "verified correct recalculation and exact terminal EOS on the same history while "
                    "the original Math failed these endpoints and free Math on the paired request was "
                    "strict. Confirmation remains frozen unless a later static causal writer separately qualifies."}
    write_json(LOCK,note)
    return p


def proof(p,role,name,data=None,bound=None):
    ref, raw = REPORT/f"{role}_{name}.json", WORK/f"{role}_{name}.json"
    if data is not None:
        PRIVATE(raw,data)
        receipt={"protocol":sha(LOCK),"model":p["models"][role],"raw":str(raw),"sha256":sha(raw)}
        if bound:
            receipt["bound"]={"path":str(bound),"sha256":sha(bound)}
        write_json(ref,receipt)
        return data
    seen=READ(ref)
    verify(LOCK,seen["protocol"])
    verify(seen["raw"],seen["sha256"])
    if link:=seen.get("bound"):
        verify(link["path"],link["sha256"])
    if seen["model"]!=p["models"][role]:
        raise ValueError("Wrong discovery model")
    return READ(seen["raw"])


def baseline(p,role,gpu):
    rows=READ(action.CASES)["dev"]
    model,tok=NATIVE.open_model(role,torch.device(f"cuda:{gpu}"),p)
    NATIVE.check_tokenizer(tok,rows)
    out={}
    for k in range(0,len(rows),p["batch"]):
        name=f"native_{k:02d}"
        if (REPORT/f"{role}_{name}.json").exists():
            obs=proof(p,role,name)
        else:
            obs=NATIVE.generation(model,tok,GROUP,rows[k:k+p["batch"]],p)
            proof(p,role,name,obs)
        out.update(obs)
    if set(out)!={q["id"] for q in rows}:
        raise ValueError("The newly authored native discovery inventory changed")
    proof(p,role,"native",out)
    print(role,"new natural",len(out),sum(q["strict"] for q in out.values()),flush=True)


def cohort(p):
    rec, book = REPORT/"cohort.json", WORK/"selected.json"
    if rec.exists():
        x=READ(rec)
        verify(LOCK,x["protocol"])
        verify(book,x["selected_sha256"])
        for f,h in x["input"].items():
            verify(f,h)
        return READ(book)
    lock=READ(LOCK)
    cases=READ(action.CASES)["dev"]
    tok=action.prior.tokenizer(p["models"][ANCHOR])
    histories=proof(p,ANCHOR,"native")
    donor=proof(p,DONOR,"native")
    options, labels = [], {}
    for q in cases:
        key=q["id"]
        b=histories[key]
        trace=ARITH.scored(q,b,tok)
        values=trace["equations"]
        labels[key]={"first_true_wrong":False,"same_model_later_true":False,"strict_anchor":b["strict"],
                     "strict_code":donor[key]["strict"],"strict_paired_anchor":histories[q["peer"]]["strict"]}
        if not values:
            continue
        first=values[0]
        labels[key]["first_true_wrong"]=first["true_equality"] and first["sign"]!=q["sign"]
        labels[key]["same_model_later_true"]=any(o["true_equality"] and o["sign"]==q["sign"] for o in values[1:])
        if not labels[key]["first_true_wrong"] or b["strict"]:
            continue
        all_ids=b["tokens"]
        text=tok.decode(all_ids,skip_special_tokens=False)
        at=ARITH.cut_for(tok,all_ids,first["end"])
        if not 0 < at <=lock["maximum_wrong_position"]:
            continue
        frozen=all_ids[:at]
        if text[first["end"]:len(tok.decode(frozen,skip_special_tokens=False))].strip():
            continue
        options.append(q | {"prefix":frozen,"exact_first_wrong":first["text"]} | labels[key])
    def rank(q):
        return (q["same_model_later_true"],not q["strict_code"],not q["strict_paired_anchor"],
                NATIVE.order("native-recheck-discovery/" + q["id"]))
    options.sort(key=rank)
    first_by_family, first_by_pair = {},{}
    for q in options:
        first_by_family.setdefault(q["family"],q["id"])
        first_by_pair.setdefault(q["pair"],q["id"])
    selected = sorted((q for q in options if first_by_pair[q["pair"]]==q["id"]),
                      key=lambda q:(first_by_family[q["family"]]!=q["id"],rank(q)))[:lock["max_pairs"]]
    PRIVATE(book,selected)
    paths = [REPORT/f"{r}_native.json" for r in action.ROLES]
    note={"protocol":sha(LOCK),"selected_sha256":sha(book),"input":{str(f):sha(f) for f in paths},
          "eligible":len(options),"selected":[q["id"] for q in selected],"classification":labels}
    write_json(rec,note)
    print("awake natural wrong equation candidates",len(options),"families",sorted({q["family"] for q in selected}),
          note["selected"],flush=True)
    return selected


def replay(p,role,gpu):
    chosen=cohort(p)
    binding=REPORT/"cohort.json"
    if not chosen:
        proof(p,role,"replay",{},binding)
        return
    tok=action.prior.tokenizer(p["models"][role])
    model,_=NATIVE.open_model(role,torch.device(f"cuda:{gpu}"),p)
    rows=READ(action.CASES)["dev"]
    active={q[k]:q["prefix"] for q in chosen for k in ("id","peer")}
    lookup={}
    for k in range(0,len(rows),p["batch"]):
        pack=rows[k:k+p["batch"]]
        scope={q["id"]:active[q["id"]] for q in pack if q["id"] in active}
        if not scope:
            continue
        name=f"replay_{k:02d}"
        if (REPORT/f"{role}_{name}.json").exists():
            out=proof(p,role,name)
        else:
            sp={q["id"]:action.prior.CertifiedDraft(forced_tokens=tuple(scope.get(q["id"],()))) for q in pack}
            raw=NATIVE.generation(model,tok,GROUP,pack,p,sp)
            out={key:raw[key] for key in scope}
            proof(p,role,name,out,binding)
        for ident,tokens in scope.items():
            if out[ident]["tokens"][:len(tokens)]!=tokens or out[ident]["applied"]!=tokens:
                raise ValueError("The hypothesized native wrong-equation fork changed its copied history")
        lookup.update(out)
    proof(p,role,"replay",lookup,binding)


def score(p):
    selected=cohort(p)
    by_id={q["id"]:q for q in READ(action.CASES)["dev"]}
    results={r:proof(p,r,"replay") for r in action.ROLES}
    baselines={r:proof(p,r,"native") for r in action.ROLES}
    tok={r:action.prior.tokenizer(p["models"][r]) for r in action.ROLES}
    cases=[]
    for q in selected:
        original=q["id"]
        sides={}
        for role in action.ROLES:
            sides[role]={}
            for side in ("id","peer"):
                key=q[side]
                score=action.evaluate(by_id[key] | {"history":q["prefix"]},results[role][key],tok[role])
                score["exact_own_baseline"]=all(
                    results[role][key][k]==baselines[role][key][k] for k in ("tokens","finish"))
                sides[role][side]=score
        eligible=(sides[ANCHOR]["id"]["exact_own_baseline"] and sides[DONOR]["id"]["strict_recomputed"]
                  and not q["same_model_later_true"] and q["strict_paired_anchor"])
        cases.append({"original":original,"peer":q["peer"],"family":q["family"],
                      "original_wrong_eq":q["exact_first_wrong"],"original_math_strict":q["strict_anchor"],
                      "paired_math_strict":q["strict_paired_anchor"],"source_equation_and_protected_pair":eligible,
                      "arms":sides})
    result={"protocol":sha(LOCK),"selected":len(cases),"rows":cases,
            "eligible_natural_same_history_sources":sum(q["source_equation_and_protected_pair"] for q in cases)}
    write_json(REPORT/"result.json",result)
    print(result,flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode",choices=("freeze","native","cohort","replay","score"))
    cli.add_argument("--gpu",type=int,choices=(0,1))
    cli.add_argument("--role",choices=action.ROLES)
    opt=cli.parse_args()
    plan=freeze()
    if opt.mode=="cohort":
        cohort(plan)
    elif opt.mode=="score":
        score(plan)
    elif opt.mode in {"native","replay"}:
        root=action.prior.row_study.base.shared.state.ladder.PAIR.OLD.linear.WORK.parent
        with (root/f"cuda{opt.gpu}.lease").open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            torch.cuda.set_device(opt.gpu)
            torch.backends.cuda.matmul.allow_tf32=False
            if opt.mode=="native":
                baseline(plan,opt.role,opt.gpu)
            else:
                replay(plan,opt.role,opt.gpu)
