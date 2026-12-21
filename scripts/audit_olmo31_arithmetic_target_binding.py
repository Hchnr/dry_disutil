"""Native target binding after two organically produced arithmetic values."""

import argparse
import re
from collections import Counter
from pathlib import Path

from tokenizers import Tokenizer

from drydistill.olmo_prefix_splice import Splice
from scripts import audit_olmo31_arithmetic_late_value_policy as late
from scripts import olmo31_arithmetic_target_binding_cases as author
from scripts.ifeval_run import sha, verify, write_json

SOURCE=late.shared
handoff=late.handoff
READ,PRIVATE=late.READ,late.PRIVATE
REPORT=late.REPORT.with_name("arithmetic_target_binding")
WORK=late.WORK.with_name("arithmetic_target_binding")
LOCK,CASES,MATCH=REPORT/"protocol.json",WORK/"cases.json",REPORT/"cohorts.json"
SELECTED=WORK/"matched.json"
ACTIONS,EDIT=REPORT/"actions.json",WORK/"actions.json"
MATH,CODE,ROLES,GROUP=late.MATH,late.CODE,late.ROLES,late.GROUP

PROMPT=("Solve this arithmetic worksheet. Work out both column values in your reasoning. "
        "Then write a separate line starting with Target: and the requested column name, "
        "and end with Answer: followed by its final integer.\n\n{}\n")
ANCHOR=re.compile(r"(?im)(?:^|\n|(?<=[.!?])[ \t]+)[ \t]*(?:\*\*)?(?:target\b[ \t]*(?:\*\*)?[ \t]*:|"
                  r"the (?:target|requested column) is\b|the question asks for(?: the)?\b)"
                  r"[ \t]*(?:\*\*)?(?P<label>amber|blue)\b")
NUMBER=re.compile(r"(?<![\d.])\d{1,6}(?:,\d{3})*(?!\d|\.\d)")


def freeze():
    if LOCK.exists():
        p=READ(LOCK)
        verify(CASES,p["cases_sha256"])
        for f,v in p["pins"].items():
            verify(f,v)
        return p
    prior=handoff.freeze()
    tok={r:Tokenizer.from_file(str(Path(prior["models"][r]["path"])/"tokenizer.json")) for r in ROLES}
    old=SOURCE.arithmetic.read_exclusion()
    old.update(tuple(q["input_ids"]) for data in READ(SOURCE.CASES).values() for q in data)
    old.update(tuple(q["input_ids"]) for q in READ(late.CASES)["confirm"])
    rows={}
    for split in ("dev","confirm"):
        data=author.rows(split)
        index={q["id"]:q for q in data}
        for q in data:
            peer=index[q["peer"]]
            if q["answer"]!=peer["other_value"] or q["other_value"]!=peer["answer"] or q["target"]!=peer["opposite"]:
                raise ValueError("The two targets must be truly swapped")
            if handoff.probe.safety.outside_scope(q["question"]):
                raise ValueError(f"Only ordinary arithmetic is allowed {q['id']}")
            q["prompt"]=PROMPT.format(q["question"])
            ids=tok[MATH].encode(q["prompt"],add_special_tokens=False).ids
            if tok[CODE].encode(q["prompt"],add_special_tokens=False).ids!=ids or tuple(ids) in old:
                raise ValueError(f"Tokenized overlap or model disagreement {q['id']}")
            old.add(tuple(ids))
            q["input_ids"]=ids
        rows[split]=sorted(data,key=lambda q:handoff.order("target-binding-v1/"+q["id"]))
    if {k:len(v) for k,v in rows.items()}!={"dev":32,"confirm":24}:
        raise ValueError("Unexpected sealed cohort count")
    REPORT.mkdir(exist_ok=True,parents=True)
    WORK.mkdir(exist_ok=True,parents=True,mode=0o700)
    PRIVATE(CASES,rows)
    files=(Path(__file__),Path(author.__file__),Path(late.__file__),Path(SOURCE.__file__),Path(handoff.__file__),
           handoff.LOCK,handoff.archive.old.CASES,handoff.CASES,SOURCE.CASES,late.CASES,
           Path("src/drydistill/olmo_fixed_shape_decode.py"),Path("src/drydistill/olmo_prefix_splice.py"))
    p={k:prior[k] for k in ("models","parameters","stops","batch","archive_limits")}
    p.update(pins={str(f):sha(f) for f in files},cases_sha256=sha(CASES),counts={k:len(v) for k,v in rows.items()},
             admission="Fixed developers' prompts request two calculated quantities and explicit target binding "
                       "before the final answer. Enroll the first native Target marker (or its natural wording) "
                       "only after both correct integers appeared before any final answer and immediately "
                       "before one real matching label token. Separate wrong from correct native selections. "
                       "A correctly committed natural peer is the matched control if it also reaches this boundary.",
             cross="First prioritize failed Math3.1 native wrong bindings; secondary failed Math3.1 with correct "
                   "binding is closure-only evidence. Code3.1 continues the actual Math3.1 prompt/history using "
                   "the identical label boundary. Observe its next token and complete free generation; no label, "
                   "number or EOS is inserted at the branch. Rank enrollment by fixed ID across structures.",
             dose="Apply only the actually selected Code3.1 different correct label to Math3.1, one nonnumeric "
                  "non-EOS token. On the original recipient, match against the actual opposite label (or self "
                  "if it already picked the opposite). On the paired successful other request, evaluate the "
                  "same label and its actual correct native other label. All completions continue freely.",
             promotion="At least three real forward rescues across at least two arithmetic structures, with "
                       "successful paired native containment and evidence the positive effect needs the actual "
                       "correct label. Only then fit a standard physical same-size model and verify the entire "
                       "new differently named, reworded confirmation cohort against teachers and checked controls.")
    write_json(LOCK,p)
    print(p["counts"],sha(LOCK),flush=True)
    return p


def save(arm,role,p,data,bound=None):
    raw=WORK/f"{role}_{arm}.json"
    PRIVATE(raw,data)
    record={"protocol":sha(LOCK),"model":p["models"][role],"raw":str(raw),"sha256":sha(raw)}
    if bound:
        record["bound"]={"path":str(bound),"sha256":sha(bound)}
    write_json(REPORT/f"{role}_{arm}.json",record)
    return data


def load(arm,role,p):
    q=READ(REPORT/f"{role}_{arm}.json")
    verify(LOCK,q["protocol"])
    verify(q["raw"],q["sha256"])
    if b:=q.get("bound"):
        verify(b["path"],b["sha256"])
    if q["model"]!=p["models"][role]:
        raise ValueError("Original model identity changed")
    return READ(q["raw"])


def capture(q,tokens,tok):
    text=tok.decode(tokens[:1536],skip_special_tokens=False)
    for m in ANCHOR.finditer(text):
        head=text[:m.start("label")]
        nums={str(int(t.replace(",",""))) for t in NUMBER.findall(head)}
        if not {q["answer"],q["other_value"]}<=nums:
            continue
        if handoff.grade(q,GROUP,head,"length")["explicit_answer"] is not None:
            continue
        lo,hi=1,min(1536,len(tokens))
        while lo<hi:
            mid=(lo+hi)//2
            if len(tok.decode(tokens[:mid],skip_special_tokens=False))>=m.end("label"):
                hi=mid
            else:
                lo=mid+1
        i=lo-1
        prefix=tok.decode(tokens[:i],skip_special_tokens=False)
        token_text=tok.decode(tokens[i:i+1],skip_special_tokens=False)
        if token_text.strip().casefold()!=m["label"].casefold() or len(prefix)>m.start("label"):
            return None,"two_values_multitoken_label"
        if text[len(prefix):m.start("label")].strip():
            return None,"two_values_unaligned_label"
        return {"prefix":tokens[:i],"position":i,"label":m["label"].title(),"native_next":tokens[i],
                "correct":m["label"].casefold()==q["target"].casefold(),"marker":m.group(0)}, "bound_after_two_values"
    if not ANCHOR.search(text):
        return None,"no_recognized_binding"
    return None,"binding_before_two_values_or_after_final"


def native(role,device):
    p=freeze()
    dev=READ(CASES)["dev"]
    model,tok=handoff.open_model(role,device,p)
    handoff.check_tokenizer(tok,dev)
    collected={}
    for k in range(0,len(dev),p["batch"]):
        arm=f"natural_{k:02d}"
        if (REPORT/f"{role}_{arm}.json").exists():
            out=load(arm,role,p)
        else:
            out=handoff.generation(model,tok,GROUP,dev[k:k+p["batch"]],p)
            save(arm,role,p,out)
        collected.update(out)
    save("natural",role,p,collected)


def select():
    p=freeze()
    if MATCH.exists():
        saved=READ(MATCH)
        verify(LOCK,saved["protocol"])
        verify(SELECTED,saved["sha256"])
        for f,d in saved["origins"].items():
            verify(f,d)
        return READ(SELECTED)
    data=READ(CASES)["dev"]
    original={r:load("natural",r,p) for r in ROLES}
    tok={r:Tokenizer.from_file(str(Path(p["models"][r]["path"])/"tokenizer.json")) for r in ROLES}
    outcomes,counts={},{}
    for r in ROLES:
        stats=Counter()
        outcomes[r]={}
        for row in data:
            obs=original[r][row["id"]]
            bound,status=capture(row,obs["tokens"],tok[r])
            stats[status]+=1
            if bound is not None:
                stats["correct_binding" if bound["correct"] else "wrong_binding"]+=1
            outcomes[r][row["id"]]={"case":row,"native":obs,"bound":bound,"status":status}
        counts[r]={"strict":sum(q["strict"] for q in original[r].values()),
                   "raw":sum(q["raw_correct"] for q in original[r].values()),
                   "eos":sum(q["finish"]=="eos" for q in original[r].values()),"states":dict(stats)}
    targets=[]
    for q in data:
        a=outcomes[MATH][q["id"]]
        if a["bound"] is None or a["native"]["strict"]:
            continue
        peer=outcomes[MATH][q["peer"]]
        protected=peer["bound"] is not None and peer["bound"]["correct"] and peer["native"]["strict"]
        targets.append((a,peer if protected else None))
    targets.sort(key=lambda row:(row[0]["bound"]["correct"],row[1] is None,
                                 handoff.order("binding-eligible-v1/"+row[0]["case"]["id"])))
    order=[]
    used=set()
    for a,b in targets:
        key=(a["bound"]["correct"],a["case"]["structure"])
        if key not in used:
            order.append((a,b))
            used.add(key)
    for a,b in targets:
        if (a,b) not in order:
            order.append((a,b))
    selected=order[:6]
    checked=0
    for a,_ in selected:
        for k in a["bound"]["prefix"]:
            if tok[MATH].id_to_token(k)!=tok[CODE].id_to_token(k):
                raise ValueError(f"A copied token changes vocabulary coordinates {a['case']['id']}")
            checked+=1
    PRIVATE(SELECTED,selected)
    inputs={str(REPORT/f"{r}_natural.json"):sha(REPORT/f"{r}_natural.json") for r in ROLES}
    write_json(MATCH,{"protocol":sha(LOCK),"sha256":sha(SELECTED),"origins":inputs,
                      "counts":counts,"eligible_wrong_bindings":sum(not a["bound"]["correct"] for a,_ in targets),
                      "eligible_correct_but_failed":sum(a["bound"]["correct"] for a,_ in targets),
                      "selected":len(selected),"copied_token_coordinates_verified":checked})
    print(counts,"eligible",len(targets),"selected",len(selected),"checked",checked,flush=True)
    return selected


def cross(device):
    p=freeze()
    mapping={q["case"]["id"]:q for q,_ in select()}
    if not mapping:
        save("same_history",CODE,p,{},MATCH)
        return
    data=READ(CASES)["dev"]
    originals=load("natural",CODE,p)
    model,tok=handoff.open_model(CODE,device,p)
    handoff.check_tokenizer(tok,data)
    results={}
    for i in range(0,len(data),p["batch"]):
        block=data[i:i+p["batch"]]
        here={q["id"]:mapping[q["id"]] for q in block if q["id"] in mapping}
        if not here:
            continue
        arm=f"same_history_{i:02d}"
        if (REPORT/f"{CODE}_{arm}.json").exists():
            out=load(arm,CODE,p)
        else:
            specs={q["id"]:Splice() for q in block}
            for key,a in here.items():
                specs[key]=Splice((),originals[key]["tokens"][0],tuple(a["bound"]["prefix"]))
            observed=handoff.generation(model,tok,GROUP,block,p,specs)
            out={i:observed[i] for i in here}
            save(arm,CODE,p,out,MATCH)
        for key,a in here.items():
            old=a["bound"]["prefix"]
            v=out[key]
            if v["tokens"][:len(old)]!=old or v["applied"]!=old:
                raise ValueError("Exact natural binding prefix did not reproduce")
        results.update(out)
    save("same_history",CODE,p,results,MATCH)


def outcome(o):
    return {k:o[k] for k in ("strict","correct","raw_correct","finish","explicit_answer")} | {
        "length":len(o["tokens"])}


def actions():
    p=freeze()
    chosen=select()
    if ACTIONS.exists():
        rec=READ(ACTIONS)
        verify(LOCK,rec["protocol"])
        verify(MATCH,rec["cohorts"])
        verify(EDIT,rec["sha256"])
        return p,READ(EDIT)
    donor=load("same_history",CODE,p)
    tok=Tokenizer.from_file(str(Path(p["models"][MATH]["path"])/"tokenizer.json"))
    actions_local=[]
    checked={}
    for target,peer in chosen:
        c=target["case"]
        i=c["id"]
        hand=donor[i]
        s=target["bound"]
        where=s["position"]
        bound=tok.decode(hand["tokens"][where:where+1],skip_special_tokens=False)
        checked[i]={"target_label":c["target"],"math_bound":s["label"],"copied_prefix":where,
                    "code_next_literal":bound, "code":outcome(hand),"math":outcome(target["native"]),
                    "mirror_available":peer is not None}
        if (s["correct"] or not hand["strict"] or len(hand["tokens"])<=where
                or bound.strip().casefold()!=c["target"].casefold()):
            continue
        token=hand["tokens"][where]
        ac={"case":c,"prefix":s["prefix"],"native":s["native_next"],"chosen":token}
        alt=None
        if peer is not None:
            row,state=peer["case"],peer["bound"]
            if tok.decode([state["native_next"]],skip_special_tokens=False).strip().casefold()==row["target"].casefold():
                target_suffix=tok.decode(s["prefix"],skip_special_tokens=False)[-40:]
                peer_suffix=tok.decode(state["prefix"],skip_special_tokens=False)[-40:]
                alt={"case":row,"prefix":state["prefix"],"native":state["native_next"],"chosen":token,
                     "state_suffix_equal":target_suffix==peer_suffix}
        actions_local.append({"target":ac,"mirror":alt})
    PRIVATE(EDIT,actions_local)
    write_json(ACTIONS,{"protocol":sha(LOCK),"cohorts":sha(MATCH),"sha256":sha(EDIT),"checks":checked})
    print("true Code adjustments",len(actions_local),"inspected",len(checked),flush=True)
    return p,actions_local


def intervene(arm,device):
    p,data=actions()
    rows=READ(CASES)["dev"]
    cases={x["case"]["id"]:x for q in data for x in (q["target"],q["mirror"]) if x is not None}
    if not cases:
        save(arm,MATH,p,{},ACTIONS)
        return
    model,tok=handoff.open_model(MATH,device,p)
    outcomes={}
    for i in range(0,len(rows),p["batch"]):
        block=rows[i:i+p["batch"]]
        sources={q["id"]:cases[q["id"]] for q in block if q["id"] in cases}
        if not sources:
            continue
        label=f"{arm}_{i:02d}"
        if (REPORT/f"{MATH}_{label}.json").exists():
            ys=load(label,MATH,p)
        else:
            specs={q["id"]:Splice() for q in block}
            for k,q in sources.items():
                token=q["chosen"] if arm=="swap" else q["native"]
                specs[k]=Splice(tuple(q["prefix"]),q["native"],(token,))
            raw=handoff.generation(model,tok,GROUP,block,p,specs)
            ys={k:raw[k] for k in sources}
            save(label,MATH,p,ys,ACTIONS)
        for k,q in sources.items():
            expect=q["chosen"] if arm=="swap" else q["native"]
            if ys[k]["applied"]!=[expect] or ys[k]["tokens"][:len(q["prefix"])]!=q["prefix"]:
                raise ValueError(f"Actual mirror/target history diverged at {k}/{arm}")
        outcomes.update(ys)
    save(arm,MATH,p,outcomes,ACTIONS)


def report():
    p,data=actions()
    baseline=load("natural",MATH,p)
    selfarm,swap={a:load(a,MATH,p) for a in ("self","swap")}.values()
    rows=[]
    wins=[]
    for q in data:
        a,b=q["target"],q["mirror"]
        key=a["case"]["id"]
        bid=b["case"]["id"] if b else None
        exact=all(selfarm[i]["tokens"]==baseline[i]["tokens"] and selfarm[i]["finish"]==baseline[i]["finish"]
                  for i in (key,bid) if i is not None)
        rec={"id":key,"structure":a["case"]["structure"],"mirror":bid,"self_exact":exact,
             "self":outcome(selfarm[key]),"swap":outcome(swap[key]),
             "source_margin":swap[key]["native_margins"][0]}
        if bid is not None:
            rec.update(mirror_self=outcome(selfarm[bid]),mirror_swap=outcome(swap[bid]),
                       mirror_margin=swap[bid]["native_margins"][0],
                       mirror_local_history_equal=b["state_suffix_equal"])
        if exact and not selfarm[key]["strict"] and swap[key]["strict"] and bid is not None and (
                selfarm[bid]["strict"] and not swap[bid]["strict"]):
            wins.append(rec)
        rows.append(rec)
    d={"lock":sha(LOCK),"cohort_sha256":sha(MATCH),"action_sha256":sha(ACTIONS),"rows":rows,
       "wins":[q["id"] for q in wins],
       "physical_gate":len(wins)>=3 and len({q["structure"] for q in wins})>=2}
    write_json(REPORT/"result.json",d)
    print(d,flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action",choices=("freeze","native","select","cross","actions","self","swap","report"))
    cli.add_argument("--role",choices=ROLES)
    cli.add_argument("--device",default="cuda:0")
    args=cli.parse_args()
    if args.action=="freeze":
        freeze()
    elif args.action=="native":
        native(args.role,args.device)
    elif args.action=="select":
        select()
    elif args.action=="cross":
        cross(args.device)
    elif args.action=="actions":
        actions()
    elif args.action in ("self","swap"):
        intervene(args.action,args.device)
    else:
        report()
