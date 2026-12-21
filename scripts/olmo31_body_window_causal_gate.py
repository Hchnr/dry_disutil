"""Swap late reasoning states while every native Code continuation starts identically."""

import argparse
import csv
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from tokenizers import Tokenizer

from drydistill.generation import prompt
from drydistill.generation_report import bootstrap
from drydistill.olmo_decode import Decoder, decoder_layer_rope
from drydistill.olmo_rope import olmo_layer_rope
from scripts import math_natural_finalization as evidence
from scripts import olmo31_first_fork_query_gate as previous
from scripts import olmo31_first_fork_state_patch as prefix
from scripts import olmo31_numeric_gain_transfer as checkpoints
from scripts import olmo_code_execution_forks as ops
from scripts import olmo_math_code_middle_transport as archives
from scripts import tf_opd_code31_reference as pools
from scripts.ifeval_run import REPORTS, sha, verify, write_json
from scripts.report_math_code_channel_formal import paired


REPORT = REPORTS / "olmo31_body_window_causal_gate"
RAW = Path("results/ifeval_fusion/olmo31_body_window_causal_gate")
PLAN = REPORT / "plan.json"
DEPTH, WIDTH, SEED = 24, 8, 20261219
MODES = ("wrong_value", "incomplete", "passing_code")
ARMS = ("stock", "math_window", "matched_sign")

PROGRAMS = (
    ("next_mirror_match(a,b)","Return increasing indices i where a[i] equals b at the index symmetrically counted from the end, for positions where both exist.","[i for i,(x,y) in enumerate(zip(a,b[::-1])) if x==y]",("[2,4,0,7],[0,9,2]",[0,2]),("[],[1]",[]),("[-1],[-1,7]",[])),
    ("negative_running_extrema(xs)","Return the positions where the running sum is strictly below zero and strictly smaller than any preceding running sum. The sum starts at zero.","[i for i in range(len(xs)) if sum(xs[:i+1])<min([0]+[sum(xs[:j+1]) for j in range(i)])]",("[-1,5,-7,5,-5,-1]",[0,2,5]),("[0,5]",[]),("[]",[])),
    ("gap_after_last_zero(xs)","Return the number of entries strictly after the last zero, or the list length if there is no zero.","len(xs)-1-max((i for i,x in enumerate(xs) if x==0),default=-1)",("[2,0,1,0,7]",1),("[4,5]",2),("[0]",0)),
    ("prefix_column_means(rows,k)","For each column index below k, return its arithmetic mean across all rows that contain that column. A missing entire column has mean None.","[sum(s)/len(s) if s else None for i in range(k) for s in [[r[i] for r in rows if len(r)>i]]]",("[[2,4],[],[6]],3",[4.0,4.0,None]),("[],2",[None,None]),("[[2]],0",[])),
    ("ascending_frequency_winners(xs)","Return the integers with a strictly higher frequency than the preceding distinct integer in ascending order. The first distinct integer is excluded.","[b for a,b in zip(sorted(set(xs)),sorted(set(xs))[1:]) if xs.count(b)>xs.count(a)]",("[8,8,2,4,4,4,9]",[4]),("[1]",[]),("[]",[])),
    ("reverse_interval_summary(xs,a,b)","Return the values in the closed interval [a,b] by walking the list backward, omitting repeated values after their first encounter in that traversal.","list(dict.fromkeys(x for x in reversed(xs) if a<=x<=b))",("[3,1,7,2,3,2],1,3",[2,3,1]),("[],0,4",[]),("[7],0,4",[])),
    ("signed_alternate_prefix(xs)","Return the running sums of the sequence x0, -x1, x2, -x3 and so on.","[sum(x*(-1)**i for i,x in enumerate(xs[:j])) for j in range(1,len(xs)+1)]",("[2,4,-1,5]",[2,-2,-3,-8]),("[]",[]),("[-3]",[-3])),
    ("window_center_positive(xs,n)","For positive odd n count complete consecutive windows of width n whose center integer is strictly greater than both endpoint integers.","sum(xs[i+n//2]>max(xs[i],xs[i+n-1]) for i in range(len(xs)-n+1))",("[1,5,2,6,1],3",2),("[3],1",0),("[],3",0)),
    ("sum_label_last_jump(rows)","For every string label, add its last two recorded integer values and sum these additions across labels. Ignore labels with just one value.","sum(sum(v[-2:]) for k in {s for s,x in rows} for v in [[x for s,x in rows if s==k]] if len(v)>=2)",("[('a',1),('b',2),('a',4),('b',3),('c',6),('a',7)]",16),("[('x',-1)]",0),("[]",0)),
    ("middle_occurrence_positions(xs)","Return the zero-based first index of each distinct integer that occurs exactly three times, ordered by that first index.","[i for i,x in enumerate(xs) if x not in xs[:i] and xs.count(x)==3]",("[3,1,3,8,1,3,1,8]",[0,1]),("[0,0,0]",[0]),("[]",[])),
    ("text_boundary_uppercase(words)","Return every word containing at least two characters whose boundary characters are both uppercase ASCII letters. Preserve original order.","[w for w in words if len(w)>1 and 'A'<=w[0]<='Z' and 'A'<=w[-1]<='Z']",("['AbC','XY','xR','T','ABa']",["AbC","XY"]),("['','A9Z']",["A9Z"]),("[]",[])),
    ("parity_start_pairs(xs)","Count adjacent pairs whose first integer is odd and second integer is even.","sum(a%2==1 and b%2==0 for a,b in zip(xs,xs[1:]))",("[3,2,5,9,0]",2),("[-1,2]",1),("[]",0)),
)


def read(path):
    return prefix.read(path)


def checked():
    p=read(PLAN)
    for f,d in p["sources"].items():
        verify(Path(f),d)
    return p


def event_position(tokens,tokenizer,answer):
    for size in range(64,len(tokens)-24,8):
        hits=evidence.events(tokenizer.decode(tokens[:size],skip_special_tokens=False),answer)
        if hits:
            return size,hits[0]["category"]
    return None,None


def freeze():
    if PLAN.exists():
        return checked()
    history,files,settings=archives.sources()
    tok=Tokenizer.from_file(settings["tokenizer"])
    math_tok=Tokenizer.from_file(str(prefix.evaluation.folder("math31")/"tokenizer.json"))
    aliases={i for i in range(tok.get_vocab_size()) if tok.id_to_token(i)!=math_tok.id_to_token(i)}
    cases={k:{} for k in MODES}
    for origin,case,c,m in history:
        row=case["row"]
        words=pools.diag.words(row["question"])
        generated=c["generated"]
        if row["task"]=="gsm_diag" and m["correct"] and m["finish"]=="eos" and len(generated)>=112:
            if not c["raw_correct"]:
                kind="wrong_value"
            elif not c["correct"] or c["finish"]!="eos":
                kind="incomplete"
            else:
                continue
            budget=1536 if origin=="long" else max(512,len(generated))
            cut=len(generated)//2
            source="midpoint_of_original_body"
            if kind=="incomplete":
                found,label=event_position(generated,tok,row["answer"])
                if found is not None:
                    cut,source=found,label
        elif row["task"]=="mbpp_diag" and c["correct"] and c["finish"]!="length" and len(generated)>=36:
            kind,budget,cut,source="passing_code",384,len(generated)//2,"midpoint_of_passing_source"
        else:
            continue
        if cut>=budget or aliases.intersection(case["input"]+generated[:cut+1]):
            continue
        cases[kind].setdefault(words,{"row":row,"ids":case["input"]+generated[:cut],"shared":generated[:cut],"split":cut,
            "limit":budget,"forced_code_action":generated[cut],"origin":origin,"mode":kind,"anchor_rule":source})
    chosen=[x for mode in MODES for x in sorted(cases[mode].values(),key=lambda x:archives.hash_key("bodywindow-"+mode,x["row"]["id"]))[:6]]
    blocked,prior_locks=pools.banned_rows()
    more=sorted({*REPORTS.glob("*/plan.json"),*REPORTS.glob("*/protocol.json"),*REPORTS.glob("*/*/plan.json")}-{PLAN})
    for f in more:
        blocked.extend(pools.row_fields(read(f)))
    blocked.extend(x["row"]["question"] for x in chosen)
    programs=pools.take("bodywindow-new-code",ops.authored(PROGRAMS,"bodywindow-blind"),12,blocked,check_ref=True)
    blocked.extend(x["question"] for x in programs)
    math=pools.take("bodywindow-new-math",pools.train_rows(),20,blocked)
    settings=settings|{"batch_size":16}
    blind=[]
    for x in programs+math:
        s,budget=prompt(x,settings)
        a=tok.encode(s,add_special_tokens=False).ids
        if a!=math_tok.encode(s,add_special_tokens=False).ids or aliases.intersection(a):
            raise ValueError("Unexpected source tokenizer mismatch")
        blind.append({"row":x,"ids":a,"limit":1024 if x["task"]=="gsm_diag" else budget})
    refs=[Path(__file__),Path(previous.__file__),Path(prefix.__file__),Path(checkpoints.__file__),Path(evidence.__file__),Path(archives.__file__),
          Path(settings["tokenizer"]),Path("src/drydistill/olmo_rope.py"),Path("src/drydistill/olmo_decode.py"),
          Path("src/drydistill/generation.py"),Path("src/drydistill/code_test.py"),*files,*prior_locks,*more]
    p={"sources":{str(f):sha(f) for f in set(refs)},"parameters":7_298_011_136,"settings":settings,"bootstrap":[10_000,SEED],
       "width":WIDTH,"depth_one_based":DEPTH,"archived_cases":chosen,"blind":blind,
       "intervention":"Same original Code actual body prefix and recorded next Code token in all 3 arms. Replace exactly the last 8 residual positions after block 24 with Math3.1 reading these very same original Code IDs. Compare clean Code and shared-across-time seeded sign flip of the same donor delta at each coordinate, scaled per position to match actual BF16 squared activation displacement. Then use only original Code weights and cached native continuation.",
       "admit":"At least three distinct mathematics items newly pass strict EOS in the Math-state arm relative to BOTH controls, including at least one from each predeclared mode; no net decrease in actual code execution vs stock control. No checkpoint is fitted on a failure of this causal gate. Fresh autonomous tasks are disjoint from archive cases and unscored unless there is a real materialized intervention."}
    REPORT.mkdir(parents=True,exist_ok=True)
    write_json(PLAN,p)
    print("locked",sha(PLAN),{mode:sum(x['mode']==mode for x in chosen) for mode in MODES},len(blind),flush=True)


def capture(model,case):
    got=[]

    def attach(_):
        def fn(_layer,_args,h):
            got.append(h[:,-WIDTH:].clone())
        return fn

    with prefix.attach(model,attach,[DEPTH]):
        y=prefix.prefill(model,case,cache=False)
    return got[0],int(y.logits.argmax(-1))


def placebo(anchor,donor,seed):
    a=anchor.float()
    delta=donor.float()-a
    wanted=delta.square().sum(-1,keepdim=True)
    sign=(2*torch.randint(2,(a.shape[-1],),generator=torch.Generator().manual_seed(seed))-1).to(a.device)
    delta=delta*sign
    lo,hi=torch.zeros_like(wanted),torch.full_like(wanted,2.)
    for _ in range(24):
        mid=(lo+hi)/2
        b=(a+mid*delta).bfloat16()
        small=(b.float()-a).square().sum(-1,keepdim=True)<wanted
        lo,hi=torch.where(small,mid,lo),torch.where(small,hi,mid)
    b=(a+((lo+hi)/2)*delta).bfloat16()
    actual=(b.float()-a).square().sum(-1,keepdim=True)
    relative=(actual-wanted).abs()/wanted.clamp_min(1e-12)
    err=float(relative.max())
    if err>.005:
        raise ValueError("The sign control missed .5% actual BF16 activation dose at a position")
    return b,err,float(wanted.sum())


def window_prefill(model,case,window,cache=True):
    def attach(_):
        def fn(_layer,_args,h):
            out=h.clone()
            out[:,-WIDTH:]=window
            return out
        return fn

    with prefix.attach(model,attach,[DEPTH]):
        return model(torch.tensor([case["ids"]],device=model.device),use_cache=cache,logits_to_keep=1)


def cache_witness(model,case,window):
    a=prefix.prefill(model,case)
    b=window_prefill(model,case,window)
    changed=[]
    for i,(x,y) in enumerate(zip(a.past_key_values.layers,b.past_key_values.layers,strict=True)):
        if not (torch.equal(x.keys[...,:-WIDTH,:],y.keys[...,:-WIDTH,:]) and torch.equal(x.values[...,:-WIDTH,:],y.values[...,:-WIDTH,:])):
            raise ValueError("Cache changed before the frozen body window")
        if not (torch.equal(x.keys,y.keys) and torch.equal(x.values,y.values)):
            changed.append(i+1)
    if not changed or any(x<=DEPTH for x in changed):
        raise ValueError("Window did not isolate upper-layer KV")
    return {"unchanged_kv_before_window":True,"affected_blocks_one_based":changed}


@torch.inference_mode()
def run():
    p=checked()
    cases=p["archived_cases"]
    if not cases:
        raise ValueError("No eligible episodes under frozen scope")
    if (REPORT/"results.json").exists():
        raise FileExistsError(REPORT/"results.json")
    math=checkpoints.load("math31")
    donor,math_top={},{}
    with olmo_layer_rope(math):
        for x in cases:
            i=x["row"]["id"]
            donor[i],math_top[i]=capture(math,x)
    del math
    torch.cuda.empty_cache()
    code=checkpoints.load("code31")
    forced={x["row"]["id"]:x["forced_code_action"] for x in cases}
    toka=Tokenizer.from_file(p["settings"]["tokenizer"])
    stock_prefill=prefix.prefill
    local={}
    controls={}
    outputs={}
    with olmo_layer_rope(code),decoder_layer_rope():
        for j,x in enumerate(cases):
            uid=x["row"]["id"]
            h,top=capture(code,x)
            controls[uid],err,dose=placebo(h,donor[uid],SEED+j)
            own=window_prefill(code,x,h,cache=False).logits
            native=stock_prefill(code,x,cache=False).logits
            if not torch.equal(own,native):
                raise ValueError("Own-state full-window replay was not an exact causal control")
            local[uid]={"held_action":forced[uid],"unmodified_native_top1":top,"math_native_top1":math_top[uid],
                        "patched_top1":int(window_prefill(code,x,donor[uid],cache=False).logits.argmax()),
                        "matched_sign_top1":int(window_prefill(code,x,controls[uid],cache=False).logits.argmax()),
                        "actual_8_state_squared_movement":dose,"max_relative_control_dose_error":err}
        witness=cache_witness(code,cases[0],donor[cases[0]["row"]["id"]])
        context=((max(len(x["ids"])+x["limit"]-x["split"] for x in cases)+63)//64)*64
        decoder=Decoder(code,batch=16,context=context)
        checks=decoder.verify(cases[0]["ids"][:48])
        if not all(checks["top1"]):
            raise ValueError("Native cache decoder failed top-1 verification")
        RAW.mkdir(parents=True,exist_ok=True)
        for name,map_ in (("stock",None),("math_window",donor),("matched_sign",controls)):
            def use(net,Case,*args,**kwargs):
                return window_prefill(net,Case,map_[Case["row"]["id"]]) if map_ is not None else stock_prefill(net,Case,*args,**kwargs)
            with patch.object(prefix,"prefill",use):
                results=prefix.decode_batches(code,decoder,toka,cases,{},p["settings"]["stops"],"first_token_only",forced)
            outputs[name]={r["id"]:r for r in results}
            if set(outputs[name])!=set(forced) or any(r["first_token"]!=forced[r["id"]] for r in results):
                raise ValueError("A matched continuation changed the forced first action or cohort")
            write_json(RAW/f"{name}.json",{"plan_sha256":sha(PLAN),"rows":results})
            print("saved",name,len(results),flush=True)
    score_gate(p,outputs,local,witness,checks)


def score_gate(p,outputs,local,witness,preflight):
    cases=p["archived_cases"]
    ids={mode:[x["row"]["id"] for x in cases if x["mode"]==mode] for mode in MODES}
    values={mode:np.array([[group[k]["strict"] for k in keys] for group in outputs.values()]) for mode,keys in ids.items() if keys}
    pts, draws=bootstrap(values,*p["bootstrap"])
    results={mode:{"counts":dict(zip(ARMS,map(int,v.sum(1)),strict=True)),
              "math_state_minus_stock":paired(pts[mode][1]-pts[mode][0],draws[mode][1]-draws[mode][0]),
              "math_state_minus_sign":paired(pts[mode][1]-pts[mode][2],draws[mode][1]-draws[mode][2]),
              "strict_advantage_over_both":[i for i in ids[mode] if outputs["math_window"][i]["strict"] and
                                           not outputs["stock"][i]["strict"] and not outputs["matched_sign"][i]["strict"]]}
             for mode,v in values.items()}
    supports=[k for mode in ("wrong_value","incomplete") for k in results.get(mode,{}).get("strict_advantage_over_both",[])]
    qualify=(len(supports)>=3 and all(results.get(k,{}).get("strict_advantage_over_both") for k in ("wrong_value","incomplete"))
             and results["passing_code"]["counts"]["math_window"]>=results["passing_code"]["counts"]["stock"])
    summary={"plan_sha256":sha(PLAN),"constructible":bool(qualify),"witness_ids":supports,"modes":results,"local":local,
             "preflight":preflight,"cache_witness":witness,"weight_edits":0,"raw_sha256":{r:sha(RAW/f"{r}.json") for r in ARMS}}
    write_json(REPORT/"results.json",summary)
    with (REPORT/"per_item.csv").open("w",newline="") as f:
        w=csv.writer(f)
        w.writerow(["id","mode","body_offset","same_initial_action",*(f"{r}_{k}" for r in ARMS for k in ("strict","raw","finish","new_after_window"))])
        for x in cases:
            k=x["row"]["id"]
            w.writerow([k,x["mode"],x["split"],x["forced_code_action"],*(q for group in outputs.values() for r in [group[k]]
                        for q in (r["strict"],r["raw"],r["finish"],r["new_after_fork"]))])
    print("causal gate",qualify,supports,results,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("freeze","run"))
    a=parser.parse_args()
    (freeze if a.action=="freeze" else run)()
