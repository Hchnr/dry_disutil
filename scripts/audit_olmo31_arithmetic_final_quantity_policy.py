"""Distinguish live answer selection from a final scorer reading two declarations."""

import argparse
import re
from dataclasses import dataclass, field
from pathlib import Path

from tokenizers import Tokenizer

from drydistill.olmo_prefix_splice import Splice
from scripts import audit_olmo31_arithmetic_target_binding as prior
from scripts import olmo31_arithmetic_final_quantity_policy_cases as author
from scripts.ifeval_run import sha, verify, write_json

handoff=prior.handoff
READ,PRIVATE=prior.READ,prior.PRIVATE
REPORT=prior.REPORT.with_name("arithmetic_final_quantity_policy")
WORK=prior.WORK.with_name("arithmetic_final_quantity_policy")
LOCK,BOOK=REPORT/"protocol.json",WORK/"cases.json"
MATH,CODE,ROLES,GROUP=prior.MATH,prior.CODE,prior.ROLES,prior.GROUP
BOX=re.compile(r"\\boxed\s*\{\s*(?P<value>\d{1,6}(?:,\d{3})*)\s*\}(?:\\[)\]]|\$)?")
MARK=re.compile(r"(?im)(?:^[ \t]*(?:\*\*)?(?:final[ \t]+answer|answer)[ \t]*:[ \t]*(?:\*\*)?|"
                r"\bthe[ \t]+(?:final[ \t]+)?answer[ \t]+is\b[ \t]*)"
                r"(?:\\\(|\$|\\boxed\s*\{)?[ \t]*(?P<value>\d{1,6})(?!\d|\.\d)")
NUM=re.compile(r"(?<![\d.])\d{1,6}(?:,\d{3})*(?!\d|\.\d)")


@dataclass
class ObserveChoice(Splice):
    alternatives: dict[str,int]=field(default_factory=dict)
    observed: dict[str,float]=field(default_factory=dict)

    def choice(self,winner,logits):
        if len(self.emitted)==len(self.forced_tokens) and tuple(self.emitted)==self.forced_tokens:
            top=logits[winner].float()
            self.observed={k:float(logits[v].float()-top) for k,v in self.alternatives.items()}
        return super().choice(winner,logits)


def boundary(tok,ids,end):
    lo,hi=1,len(ids)
    while lo<hi:
        mid=(lo+hi)//2
        if len(tok.decode(ids[:mid],skip_special_tokens=False))>=end:
            hi=mid
        else:
            lo=mid+1
    return lo


def double_box(q,result,tok):
    tokens=result["tokens"]
    text=tok.decode(tokens,skip_special_tokens=False)
    boxes=list(BOX.finditer(text))
    if len(boxes)<2 or result["explicit_answer"]!=q["other_value"] or result["finish"]!="eos":
        return None
    a,b=boxes[-2:]
    x,y=(m["value"].replace(",","") for m in (a,b))
    if x!=q["answer"] or y!=q["other_value"] or b.end()-a.start()>160:
        return None
    width=boundary(tok,tokens,a.end())
    prefix=tokens[:width]
    decoded=tok.decode(prefix,skip_special_tokens=False)
    if len(decoded)!=a.end() and decoded[a.end():].strip():
        return None
    if handoff.grade(q,GROUP,decoded,"length")["explicit_answer"]!=q["answer"]:
        return None
    return prefix


def freeze():
    if LOCK.exists():
        p=READ(LOCK)
        verify(BOOK,p["cases_sha256"])
        for f,h in p["pins"].items():
            verify(f,h)
        return p
    src=prior.freeze()
    toks={r:Tokenizer.from_file(str(Path(src["models"][r]["path"])/"tokenizer.json")) for r in ROLES}
    old_rows=READ(prior.CASES)["dev"]
    old_map={q["id"]:q for q in old_rows}
    old=prior.load("natural",MATH,src)
    older={tuple(q["input_ids"]) for q in old_rows+READ(prior.CASES)["confirm"]}
    collection=[]
    for q in old_rows:
        anchor=double_box(q,old[q["id"]],toks[MATH])
        if anchor:
            collection.append({"primary":q,"peer":old_map[q["peer"]],"prefix":anchor})
    all_valid=len(collection)
    collection.sort(key=lambda row:handoff.order("real-two-box-prefix-v1/"+row["primary"]["id"]))
    taken, seen, used=[],set(),set()
    for row in collection:
        s=row["primary"]["structure"]
        if s not in seen and row["primary"]["pair"] not in used:
            taken.append(row)
            seen.add(s)
            used.add(row["primary"]["pair"])
    for row in collection:
        if len(taken)>=6:
            break
        if row["primary"]["pair"] not in used:
            taken.append(row)
            used.add(row["primary"]["pair"])
    for q in taken:
        for token in q["prefix"]:
            if toks[MATH].id_to_token(token)!=toks[CODE].id_to_token(token):
                raise ValueError("A copied token would change its coordinates")
    new={}
    for split in ("dev","confirm"):
        rows=author.rows(split)
        for q in rows:
            q["prompt"]=("Solve the following arithmetic problem. Explain the calculation, then give one "
                         f"final value on a line headed Answer:.\n\n{q['question']}\n")
            q["input_ids"]=ids=toks[MATH].encode(q["prompt"],add_special_tokens=False).ids
            if ids!=toks[CODE].encode(q["prompt"],add_special_tokens=False).ids or tuple(ids) in older:
                raise ValueError(f"Tokenizer mismatch or repeated earlier input {q['id']}")
            if handoff.probe.safety.outside_scope(q["question"]):
                raise ValueError(f"Not ordinary arithmetic {q['id']}")
            older.add(tuple(ids))
        new[split]=sorted(rows,key=lambda q:handoff.order("final-quantity-v1/"+q["id"]))
    REPORT.mkdir(exist_ok=True,parents=True)
    WORK.mkdir(exist_ok=True,parents=True,mode=0o700)
    PRIVATE(BOOK,{"boxes":taken,"ordinary":new})
    pins=(Path(__file__),Path(author.__file__),Path(prior.__file__),prior.LOCK,prior.CASES,
          prior.REPORT/"math31_natural.json",prior.REPORT/"code_natural.json",
          Path("src/drydistill/olmo_decode.py"),Path("src/drydistill/olmo_fixed_shape_decode.py"),
          Path("src/drydistill/olmo_prefix_splice.py"))
    p={k:src[k] for k in ("models","parameters","stops","batch","archive_limits")}
    p.update(pins={str(f):sha(f) for f in pins},cases_sha256=sha(BOOK),
             original_cases=len(old_rows),old_marked_other=sum(old[q["id"]]["explicit_answer"]==q["other_value"] for q in old_rows),
             authentic_double_box_count=all_valid,paired_boxes=len(taken),
             counts={s:len(rows) for s,rows in new.items()},
             scope="Separate listing both correct column results from selecting the incorrect quantity only. "
                   "In already exposed development only, copy the recipient's actual answer history through its "
                   "first boxed requested number, before its later boxed alternate. Continue both teachers on "
                   "the original question and paired question where that same number is not requested. "
                   "Never force a new answer number, label, or EOS after the history.",
             decision="Use an additional ordinary-prompt development panel that asks for only one quantity. "
                      "A genuinely wrong final-decision source must naturally provide a single explicit "
                      "alternate integer, after both quantities were naturally calculated, while the paired "
                      "recipient strictly succeeds. Before copying, ensure both competing integers occupy "
                      "one verified token each. Continue Code3.1 from the Math3.1 native prediction point; "
                      "its preferred action and complete strict continuation are checked separately.",
             physical_gate="Only a signal that repeats across at least three held-out-from-fit development "
                           "examples in at least two arithmetic structures with intact matched opposite "
                           "directions can qualify for low-rank physical fitting. Confirm using full native "
                           "independent release and equal-dose control on the untouched 24-case cohort.")
    write_json(LOCK,p)
    print({k:p[k] for k in ("original_cases","old_marked_other","authentic_double_box_count","paired_boxes","counts")},
          sha(LOCK),flush=True)
    return p


def save(role,tag,p,data,bound=None):
    raw=WORK/f"{role}_{tag}.json"
    PRIVATE(raw,data)
    rec={"protocol":sha(LOCK),"model":p["models"][role],"raw":str(raw),"sha256":sha(raw)}
    if bound:
        rec["bound"]={"path":str(bound),"sha256":sha(bound)}
    write_json(REPORT/f"{role}_{tag}.json",rec)
    return data


def load(role,tag,p):
    q=READ(REPORT/f"{role}_{tag}.json")
    verify(LOCK,q["protocol"])
    verify(q["raw"],q["sha256"])
    if b:=q.get("bound"):
        verify(b["path"],b["sha256"])
    if q["model"]!=p["models"][role]:
        raise ValueError("Model identity changed")
    return READ(q["raw"])


def boxes(role,device):
    p=freeze()
    matches=READ(BOOK)["boxes"]
    if not matches:
        save(role,"boxed_crossover",p,{})
        return
    originals=READ(prior.CASES)["dev"]
    native=prior.load("natural",role,prior.freeze())
    scope={q[side]["id"]:q["prefix"] for q in matches for side in ("primary","peer")}
    if len(scope)!=2*len(matches):
        raise ValueError("Duplicate opposite query in crossover")
    model,tok=handoff.open_model(role,device,p)
    handoff.check_tokenizer(tok,originals)
    total={}
    for k in range(0,len(originals),p["batch"]):
        block=originals[k:k+p["batch"]]
        selected={q["id"]:scope[q["id"]] for q in block if q["id"] in scope}
        if not selected:
            continue
        tag=f"boxed_crossover_{k:02d}"
        if (REPORT/f"{role}_{tag}.json").exists():
            out=load(role,tag,p)
        else:
            profiles={q["id"]:Splice() for q in block}
            for i,h in selected.items():
                profiles[i]=Splice((),native[i]["tokens"][0],tuple(h))
            caught=handoff.generation(model,tok,GROUP,block,p,profiles)
            out={i:caught[i] for i in selected}
            save(role,tag,p,out)
        for i,h in selected.items():
            if out[i]["applied"]!=h or out[i]["tokens"][:len(h)]!=h:
                raise ValueError("Natural already boxed history did not reproduce")
        total.update(out)
    save(role,"boxed_crossover",p,total)


def ordinary(role,device):
    p=freeze()
    rows=READ(BOOK)["ordinary"]["dev"]
    model,tok=handoff.open_model(role,device,p)
    handoff.check_tokenizer(tok,rows)
    total={}
    for k in range(0,len(rows),p["batch"]):
        part=rows[k:k+p["batch"]]
        tag=f"ordinary_{k:02d}"
        if (REPORT/f"{role}_{tag}.json").exists():
            data=load(role,tag,p)
        else:
            data=handoff.generation(model,tok,GROUP,part,p)
            save(role,tag,p,data)
        total.update(data)
    save(role,"ordinary",p,total)


def result(o):
    return {k:o[k] for k in ("strict","correct","raw_correct","finish","explicit_answer")} | {"length":len(o["tokens"])}


def report_boxes():
    p=freeze()
    base_models={r:prior.load("natural",r,prior.freeze()) for r in ROLES}
    candidates={r:load("boxed_crossover",r,p) for r in ROLES}
    rows=[]
    for e in READ(BOOK)["boxes"]:
        a,b=(e[k] for k in ("primary","peer"))
        ids=(a["id"],b["id"])
        cell={r:{"original":[result(base_models[r][k]) for k in ids],
                 "shared_history":[result(candidates[r][k]) for k in ids]} for r in ROLES}
        exact=all(candidates[MATH][a["id"]][k]==base_models[MATH][a["id"]][k] for k in ("tokens","finish","strict"))
        rows.append({"case":a["id"],"peer":b["id"],"correct_first":a["answer"],"other":b["answer"],
                     "structure":a["structure"],"prefix":len(e["prefix"]),"self_exact":exact,"models":cell})
    write_json(REPORT/"boxed_results.json",{"protocol":sha(LOCK),"rows":rows})
    print(rows,flush=True)


def capture_number(case,native,tok,side):
    t=native["tokens"]
    text=tok.decode(t,skip_special_tokens=False)
    markers=list(MARK.finditer(text))
    if len(markers)!=1:
        return None,"no_single_scalar_answer_line"
    m=markers[0]
    label=m["value"]
    if label!=case[side] or str(native["explicit_answer"])!=label:
        return None,"not_requested_scalar_class"
    earlier={s.replace(",","") for s in NUM.findall(text[:m.start()])}
    if not {case["answer"],case["alternative"]}<=earlier:
        return None,"two_values_not_naturally_emitted"
    # The two alternatives must be individual integer tokens in the active vocabulary.
    ids={name:tok.encode(case[name],add_special_tokens=False).ids for name in ("answer","alternative")}
    if any(len(v)!=1 for v in ids.values()):
        return None,"not_single_integer_token_pair"
    step=boundary(tok,t,m.end("value"))-1
    prefix=tok.decode(t[:step],skip_special_tokens=False)
    if (t[step]!=ids[side][0] or len(prefix)>m.start("value")
            or text[len(prefix):m.start("value")].strip() or step>=1536):
        return None,"not_exact_scalar_token_boundary"
    return {"row":case,"prefix":t[:step],"step":step,"native":t[step],
            "options":{a:v[0] for a,v in ids.items()}}, "eligible"


def ordinary_select():
    p=freeze()
    match=REPORT/"ordinary_cohort.json"
    raw=WORK/"ordinary_edges.json"
    if match.exists():
        saved=READ(match)
        verify(LOCK,saved["protocol"])
        verify(raw,saved["sha256"])
        for path,digest in saved["inputs"].items():
            verify(path,digest)
        return READ(raw)
    book=READ(BOOK)["ordinary"]["dev"]
    lookup={q["id"]:q for q in book}
    t=Tokenizer.from_file(str(Path(p["models"][MATH]["path"])/"tokenizer.json"))
    other=Tokenizer.from_file(str(Path(p["models"][CODE]["path"])/"tokenizer.json"))
    native=load(MATH,"ordinary",p)
    seen={}
    eligible=[]
    for q in book:
        key=q["id"]
        datum=native[key]
        alternate=datum["explicit_answer"]==q["alternative"] and not datum["strict"]
        if not alternate:
            seen[key]="not_an_explicit_alternate"
            continue
        candidate,status=capture_number(q,datum,t,"alternative")
        seen[key]=status
        peer=lookup[q["peer"]]
        twin=native[peer["id"]]
        if candidate and twin["strict"]:
            other_edge,_=capture_number(peer,twin,t,"answer")
            if other_edge:
                if any(t.id_to_token(k)!=other.id_to_token(k) for k in candidate["prefix"]):
                    raise ValueError("Teacher pre-answer history coordinates differ")
                eligible.append({"wrong":candidate,"protected":other_edge})
        if candidate and not any(row["wrong"]["row"]["id"]==key for row in eligible):
            seen[key]="wrong_edge_with_no_verified_protected_peer"
    eligible.sort(key=lambda x:handoff.order("paired-quantity-edge/"+x["wrong"]["row"]["id"]))
    selected,groups=[],set()
    for q in eligible:
        f=q["wrong"]["row"]["family"]
        if f not in groups:
            selected.append(q)
            groups.add(f)
    for q in eligible:
        if len(selected)==6:
            break
        if q not in selected:
            selected.append(q)
    PRIVATE(raw,selected)
    files={str(REPORT/f"{role}_ordinary.json"):sha(REPORT/f"{role}_ordinary.json") for role in ROLES}
    write_json(match,{"protocol":sha(LOCK),"sha256":sha(raw),"inputs":files,"statuses":seen,
                      "count":len(selected),"families":sorted(groups)})
    print("Matched genuine numerical choices",len(selected),sorted(groups),flush=True)
    return selected


def ordinary_cross(device):
    p=freeze()
    data=ordinary_select()
    sources={q["wrong"]["row"]["id"]:q["wrong"] for q in data}
    bound=REPORT/"ordinary_cohort.json"
    if not sources:
        save(CODE,"ordinary_cross",p,{},bound)
        return
    rows=READ(BOOK)["ordinary"]["dev"]
    nat=load(CODE,"ordinary",p)
    model,tok=handoff.open_model(CODE,device,p)
    handoff.check_tokenizer(tok,rows)
    combined={}
    for k in range(0,len(rows),p["batch"]):
        block=rows[k:k+p["batch"]]
        active={q["id"]:sources[q["id"]] for q in block if q["id"] in sources}
        if not active:
            continue
        tag=f"ordinary_cross_{k:02d}"
        if (REPORT/f"{CODE}_{tag}.json").exists():
            out=load(CODE,tag,p)
        else:
            splices={q["id"]:Splice() for q in block}
            for i,q in active.items():
                splices[i]=ObserveChoice((),nat[i]["tokens"][0],tuple(q["prefix"]),alternatives=q["options"])
            evaluated=handoff.generation(model,tok,GROUP,block,p,splices)
            out={i:evaluated[i] | {"decision_margin":splices[i].observed} for i in active}
            save(CODE,tag,p,out,bound)
        for i,q in active.items():
            if out[i]["applied"]!=q["prefix"] or out[i]["tokens"][:q["step"]]!=q["prefix"]:
                raise ValueError("Original arithmetic decision history did not reproduce")
        combined.update(out)
    save(CODE,"ordinary_cross",p,combined,bound)


def report_ordinary():
    p=freeze()
    selected=ordinary_select()
    alt=load(CODE,"ordinary_cross",p)
    base={r:load(r,"ordinary",p) for r in ROLES}
    result_rows=[]
    for item in selected:
        q=item["wrong"]
        ident=q["row"]["id"]
        adopted=alt[ident]
        crossed=adopted["tokens"][q["step"]:q["step"]+1]
        truth=crossed==[q["options"]["answer"]]
        result_rows.append({"id":ident,"peer":item["protected"]["row"]["id"],"family":q["row"]["family"],
                            "chosen_by_code":truth,"strict_code_same_history":adopted["strict"],
                            "actual_code_decision_logits":adopted["decision_margin"],"code_complete":result(adopted)})
    qualified=[q for q in result_rows if q["chosen_by_code"] and q["strict_code_same_history"]]
    report={"protocol":sha(LOCK),"native":{r:{"strict":sum(o["strict"] for o in values.values()),
        "raw":sum(o["raw_correct"] for o in values.values()),"eos":sum(o["finish"]=="eos" for o in values.values())}
        for r,values in base.items()},"rows":result_rows,"qualified":len(qualified),
        "gate":len(qualified)>=3 and len({q["family"] for q in qualified})>=2}
    write_json(REPORT/"ordinary_result.json",report)
    print(report,flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action",choices=("freeze","boxes","ordinary","report_boxes","select_ordinary",
                                       "ordinary_cross","report_ordinary"))
    cli.add_argument("--role",choices=ROLES)
    cli.add_argument("--device",default="cuda:0")
    args=cli.parse_args()
    if args.action=="freeze":
        freeze()
    elif args.action=="boxes":
        boxes(args.role,args.device)
    elif args.action=="ordinary":
        ordinary(args.role,args.device)
    elif args.action=="report_boxes":
        report_boxes()
    elif args.action=="select_ordinary":
        ordinary_select()
    elif args.action=="ordinary_cross":
        ordinary_cross(args.device)
    else:
        report_ordinary()
