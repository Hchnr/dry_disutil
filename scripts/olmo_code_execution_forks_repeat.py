"""Freeze one extra development batch for the failed three-fork support gate."""

import argparse
from pathlib import Path

import torch
from tokenizers import Tokenizer

from drydistill.olmo_rope import olmo_layer_rope
from scripts import olmo_code_execution_forks as base
from scripts.ifeval_run import sha, write_json


REPORT, WORK, CACHE, PLAN = base.REPORT, base.WORK, base.CACHE, base.PLAN
REPEAT = REPORT / "support_replication"
LOCK = REPEAT / "plan.json"
original_choose = base.choose_episodes

EXTRA = (
    ("bridge_lengths(xs)", "Return the lengths of every consecutive group of equal integers in the input, retaining the order of the groups.", "[sum(1 for _ in g) for _,g in __import__('itertools').groupby(xs)]", ("[8,8,1,8]",[2,1,1]),("[]",[]),("[0,0]",[2])),
    ("earliest_weight_peak(xs)", "Return the index of the first maximum in a list of integer weights, or minus one for the empty list.", "xs.index(max(xs)) if xs else -1", ("[4,9,1,9]",1),("[]",-1),("[-1,-3]",0)),
    ("nonzero_labels(labels)", "Count how many distinct labels occur an odd number of times.", "sum(labels.count(k)%2 for k in set(labels))", ("['p','p','q','r','r','r']",2),("[]",0),("['e','e']",0)),
    ("delete_open_edges(seq,k)", "Return the list after removing its first and last k items. If the deleted ranges overlap the result is empty.", "seq[k:len(seq)-k] if k else seq[:]", ("[7,1,3,2],1",[1,3]),("[9],1",[]),("[9],0",[9])),
    ("count_high_deltas(xs,k)", "Count adjacent pairs where the later integer exceeds the earlier integer by at least k.", "sum(b-a>=k for a,b in zip(xs,xs[1:]))", ("[1,4,2,7],3",2),("[],2",0),("[1,1],0",1)),
    ("take_latest_indexed(rows)", "For each text key in a list of key and integer pairs, return a dictionary with the value from its most recent occurrence.", "dict(rows)", ("[('a',4),('b',8),('a',0)]",{"a":0,"b":8}),("[]",{}),("[('a',0),('a',-2)]",{"a":-2})),
    ("wrapped_truncation(x,k)", "Return the smallest integer multiple of the positive integer k greater than or equal to integer x.", "((x+k-1)//k)*k", ("11,4",12),("-9,4",-8),("12,4",12)),
    ("strided_groups(xs,k)", "Return k sublists containing entries at each successive zero-based offset modulo k, including empty sublists and preserving the order.", "[xs[i::k] for i in range(k)]", ("[4,5,3,2,7],3",[[4,2],[5,7],[3]]),("[2],3",[[2],[],[]]),("[],2",[[],[]])),
)


def freeze():
    original=base.checked()
    history,_,_=base.previous.sources()
    blocked,sources=base.pools.banned_rows()
    for path in sorted(base.REPORTS.glob("*/plan.json")):
        blocked.extend(base.pools.row_fields(base.read(path)))
        sources.append(path)
    blocked.extend(c["row"]["question"] for _,c,_,_ in history)
    tok=Tokenizer.from_file(original["settings"]["tokenizer"])
    other=Tokenizer.from_file(str(base.MODELS["math31"]/"tokenizer.json"))
    rows=base.pools.take("execution-forks-repeat",base.authored(EXTRA,"execrepeat"),8,blocked,check_ref=True)
    training=base.pack_code(rows,original["settings"],tok)
    for c in training:
        text,_=base.prompt(c["row"],original["settings"])
        if other.encode(text,add_special_tokens=False).ids!=c["input"]:
            raise ValueError("New support prompts use different ordinary IDs")
    required=[Path(__file__),PLAN,*[base.raw("train",r) for r in ("code31","math31")],*sources]
    checked={str(f):sha(f) for f in sorted(set(required))}
    next_plan=original | {"files":original["files"] | checked,"training_cases":training,
                          "original_preflight":"Original frozen discovery returned two eligible events, lower than the fixed three-event requirement.",
                          "replication":"One additional fixed eight-program support batch, both formats. Combine all original and supplemental verified native teacher trajectories and archives, deduplicated. Expand Code intake to 23 program trajectories. Keep dose cap, row controls, selection criteria and the original 56 blind items."}
    REPEAT.mkdir(parents=True,exist_ok=True)
    if LOCK.exists():
        if base.read(LOCK)!=next_plan:
            raise ValueError("The supplemental support lock has changed")
    else:
        write_json(LOCK,next_plan)
    return next_plan


def extra_paths(plan):
    roles=("code31","math31")
    data=[base.recorded("train",r) for r in roles]
    first=base.read(PLAN)
    old=[base.previous.records(WORK/f"train_{r}.json",PLAN,base.manifest(r),"plan_sha256","checkpoint_sha256") for r in roles]
    paths,guards=original_choose(plan)
    combined={x[0]["row"]["id"]:x for x in paths}
    history,_,_=base.previous.sources()
    records=[(case,a,b) for _,case,a,b in history if case["row"]["task"]=="mbpp_diag"]
    for split,runs in ((plan["training_cases"],data),(first["training_cases"],old)):
        for case in split:
            key=case["row"]["id"]
            records.append((case,runs[0][key],runs[1][key]))
    for case,code,math in records:
        if code["correct"] and code["finish"]!="length" and not set(plan["reserved_aliases"]).intersection(
                    case["input"]+code["generated"]+math["generated"]):
            combined.setdefault(case["row"]["id"],(case,code,math))
    seen=set()
    verified=[]
    for case,code,math in sorted(combined.values(),key=lambda x:(bool(x[2]["correct"]),
                        base.previous.hash_key("exec-repeat-code",x[0]["row"]["id"]))):
        key=(case["row"]["task"],base.pools.diag.words(case["row"]["question"]))
        if key not in seen:
            seen.add(key)
            verified.append((case,code,math))
    return verified[:23],guards


def bind():
    base.REPORT,base.WORK,base.CACHE=REPEAT,WORK/"support_replication",CACHE/"support_replication"
    base.PLAN,base.FIT=LOCK,REPEAT/"fit.json"
    base.MODELS={**base.MODELS,"repair":base.CACHE/"repair","control":base.CACHE/"control"}
    base.choose_episodes=extra_paths


@torch.inference_mode()
def diagnose(stage):
    plan=base.checked()
    model=base.previous.model("math31")
    tok=Tokenizer.from_file(plan["settings"]["tokenizer"])
    paths,groups=base.choose_episodes(plan)
    with olmo_layer_rope(model):
        cases,tokens,sequences=base.probe(model,plan,tok,paths)
    receipt={"plan_sha256":sha(base.PLAN),"events":cases,"input_tokens":tokens,"model_sequences":sequences,
             "eligible_anchors":len(paths),"guard_counts":[len(g) for g in groups]}
    write_json(base.REPORT/f"{stage}_diagnosis.json",receipt)
    print(len(cases),[(x["id"],x["stage"],x["winner_text"],x["loser_text"],x["mutant_verdict"]) for x in cases],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("diagnose-original","freeze","train","fit","export","blind","score","diagnose"))
    p.add_argument("--role",choices=tuple(base.MODELS))
    a=p.parse_args()
    if a.action=="diagnose-original":
        diagnose("original")
    elif a.action=="freeze":
        freeze()
        print(sha(LOCK),flush=True)
    else:
        bind()
        base.checked()
        if a.action=="fit":
            base.fit()
        elif a.action=="export":
            base.export()
        elif a.action=="score":
            base.summarize()
        elif a.action=="diagnose":
            diagnose("repeat")
        elif a.role:
            base.run(a.action,a.role)
        else:
            p.error("Specify a role")
