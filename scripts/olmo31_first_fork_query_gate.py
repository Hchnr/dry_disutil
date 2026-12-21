"""Verify independent first-action rescues before editing one stock Code query tensor."""

import argparse
import json
import re
from fractions import Fraction
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer

from drydistill.generation import prompt
from drydistill.olmo_decode import Decoder, decoder_layer_rope
from drydistill.olmo_rope import olmo_layer_rope
from scripts import olmo31_first_fork_state_patch as prior
from scripts import olmo31_numeric_gain_transfer as load_path
from scripts import olmo_code_execution_forks as ops
from scripts import olmo_math_code_middle_transport as archives
from scripts import tf_opd_code31_reference as pools
from scripts.ifeval_run import REPORTS, sha, verify, write_json


REPORT = REPORTS / "olmo31_first_fork_query_edit"
PLAN = REPORT / "plan.json"
GATE = REPORT / "causal_gate.json"
CACHE = Path("/tmp/dry_disutil_20261218/olmo31_first_fork_query_edit")
RAW = Path("results/ifeval_fusion/olmo31_first_fork_query_edit")
DEPTH, MIN_WITNESSES = 24, 3
KEY = "model.layers.24.self_attn.q_proj.weight"
SEED = 20261219
PROGRAMS = (
    ("surviving_even_position_values(xs)", "Remove negative integers, then return the elements at even zero-based positions of what remains.", "[x for x in xs if x>=0][::2]", ("[9,-1,2,-4,3,8]",[9,3]), ("[-5,-2]",[]), ("[0]",[0])),
    ("first_signed_mirror_pair(xs)", "Return the first index whose value is the negative of its opposite-end counterpart and is nonzero, or minus one.", "next((i for i,v in enumerate(xs) if v and v==-xs[-1-i]),-1)", ("[5,1,2,-1,7]",1), ("[2,-2]",0), ("[0,3,0]",-1)),
    ("divisible_pairs_by_key(rows,k)", "Return each integer key whose values are all divisible by positive k, in ascending key order.", "[x for x in sorted({i for i,v in rows}) if all(v%k==0 for i,v in rows if i==x)]", ("[(2,8),(1,3),(2,6),(4,0)],2",[2,4]), ("[],2",[]), ("[(9,1),(9,3)],1",[9])),
    ("remove_singletons_inward(words)", "Remove each word that occurs only once and reverse the remaining sequence.", "[x for x in words[::-1] if words.count(x)>1]", ("['x','a','x','b','a']",["a","x","a","x"]), ("[]",[]), ("['p','q']",[])),
    ("diagonal_above_threshold(rows,t)", "Count entries strictly above threshold t at column index at least their row index. Rows may have different lengths.", "sum(x>t for i,row in enumerate(rows) for x in row[i:])", ("[[5,4],[9,4],[8],[]],3",3), ("[],4",0), ("[[3]],3",0)),
    ("latest_three_way_join(a,b,c)", "Return the last index in the common prefix at which the three integer lists have equal values, or minus one.", "max((i for i,(x,y,z) in enumerate(zip(a,b,c)) if x==y==z),default=-1)", ("[0,1,3,4],[0,2,3,4],[0,1,3]",2), ("[],[1],[1]",-1), ("[8],[8],[9]",-1)),
    ("two_sided_trim(xs,k)", "Return the sequence after removing its first and last k entries. Return the empty list if the two cuts overlap.", "xs[k:max(k,len(xs)-k)]", ("[1,2,3,4,5],2",[3]), ("[3,2],2",[]), ("[7,1],0",[7,1])),
    ("rising_prefix_threshold(xs,t)", "Return the zero-based indices where the running sum first moves from strictly below t to at least t. Count every upward crossing and start the running sum at zero.", "[i for i in range(len(xs)) if sum(xs[:i])<t<=sum(xs[:i+1])]", ("[4,3,-6,7],5",[1,3]), ("[],0",[]), ("[-1,2],0",[1])),
    ("compressed_nonzero_groups(xs)", "Replace each maximal run of zeros by one zero, leaving all nonzero entries untouched.", "[x for i,x in enumerate(xs) if x or i==0 or xs[i-1]]", ("[0,0,4,4,0,0,7,0]",[0,4,4,0,7,0]), ("[]",[]), ("[4,4]",[4,4])),
    ("sum_unpaired_tail(a,b)", "Return the sum of entries that have no same-index partner in the other list.", "sum(a[len(b):])+sum(b[len(a):])", ("[1,2,3,4],[6]",9), ("[],[-5,4]",-1), ("[5],[4]",0)),
    ("minimum_positive_consecutive_distance(a)", "Among adjacent entries in the given order return the smallest strictly positive absolute difference, or zero if none.", "min((abs(x-y) for x,y in zip(a,a[1:]) if x!=y),default=0)", ("[4,4,6,10,9]",1), ("[7,7]",0), ("[]",0)),
    ("interval_edge_labels(xs,lo,hi)", "Return a list of counts: entries below lo, entries within [lo,hi], and entries above hi. Count every occurrence.", "[sum(x<lo for x in xs),sum(lo<=x<=hi for x in xs),sum(x>hi for x in xs)]", ("[-2,0,4,2,0],0,2",[1,3,1]), ("[],0,0",[0,0,0]), ("[0,0],0,0",[0,2,0])),
    ("odd_frequency_extreme(xs)", "Return the maximum integer that appears an odd number of times, or None when there is none.", "max((x for x in set(xs) if xs.count(x)%2),default=None)", ("[7,2,7,1,2,2]",2), ("[-3,4,4]",-3), ("[]",None)),
    ("fixed_stride_prefix_sum(xs,k)", "For positive k return the sums of nonoverlapping complete blocks of k integers; ignore the final partial block.", "[sum(xs[i:i+k]) for i in range(0,len(xs)-k+1,k)]", ("[3,4,-3,0,9],2",[7,-3]), ("[],3",[]), ("[8],1",[8])),
    ("balanced_word_ends(words)", "Return words of length at least two whose first and last characters match exactly, preserving the original order.", "[w for w in words if len(w)>=2 and w[0]==w[-1]]", ("['lool','wow','Wow','a','aa']",["lool","wow","aa"]), ("[]",[]), ("['','aba']",["aba"])),
    ("next_higher_record_at_least(xs,t)", "Return positions of values at least t that strictly exceed all earlier values. The first entry is a record if it reaches t.", "[i for i,x in enumerate(xs) if x>=t and (i==0 or x>max(xs[:i]))]", ("[1,4,4,2,7,6],3",[1,4]), ("[],0",[]), ("[-3,-2],-3",[0,1])),
)


def read(path):
    return json.loads(Path(path).read_bytes())


def checked():
    p = read(PLAN)
    for path, digest in p["sources"].items():
        verify(Path(path), digest)
    return p


def freeze():
    if PLAN.exists():
        return checked()
    rows, sources, cfg = archives.sources()
    prior_plan, prior_result = read(prior.PLAN), read(prior.REPORT / "scores.json")
    tok = Tokenizer.from_file(cfg["tokenizer"])
    math_tok = Tokenizer.from_file(str(prior.evaluation.folder("math31") / "tokenizer.json"))
    aliases = set(prior_plan["aliases"])
    forbidden = {pools.diag.words(x["row"]["question"]) for x in prior_plan["blind"]}
    forms, guards = {}, {}
    for source, case, code, math in rows:
        r = case["row"]
        digest = pools.diag.words(r["question"])
        if digest in forbidden:
            continue
        if r["task"] == "gsm_diag" and math["correct"] and math["finish"]=="eos" and not code["raw_correct"]:
            item = prior.extract({"row":r,"ids":case["input"],"limit":1024},code,math,aliases,tok)
            if item and not aliases.intersection(item["ids"]):
                forms.setdefault(digest,item | {"source_pool":source})
        if code["correct"] and code["finish"]!="length" and not aliases.intersection(code["generated"]):
            domain = "code" if r["task"]=="mbpp_diag" else "math"
            ids = case["input"]+code["generated"]
            picks = list(range(len(case["input"])-1,len(ids)-1))
            idxs = [picks[i] for i in np.linspace(0,len(picks)-1,min(12,len(picks)),dtype=int)] if picks else []
            if idxs:
                guards.setdefault(digest,{"id":r["id"],"question":r["question"],"domain":domain,"ids":ids,"positions":idxs})
    selected = sorted(forms.values(),key=lambda x: archives.hash_key("query-causal-fit",x["row"]["id"]))[:14]
    protected = {d: sorted((x for x in guards.values() if x["domain"]==d),key=lambda x: archives.hash_key("query-gate-guard-"+d,x["id"]))[:8]
                 for d in ("code","math")}
    blocked, old = pools.banned_rows()
    locked = sorted(REPORTS.glob("*/plan.json"))
    for p in locked:
        blocked.extend(pools.row_fields(read(p)))
    blocked.extend(x["row"]["question"] for x in selected)
    blocked.extend(x["question"] for group in protected.values() for x in group)
    programs = pools.take("querygate-new-code",ops.authored(PROGRAMS,"querygate-blind"),16,blocked,check_ref=True)
    blocked.extend(x["question"] for x in programs)
    math = pools.take("querygate-new-math",pools.train_rows(),24,blocked)
    cfg = cfg | {"batch_size":16}
    fresh = []
    for r in programs+math:
        text,budget = prompt(r,cfg)
        ids = tok.encode(text,add_special_tokens=False).ids
        if ids!=math_tok.encode(text,add_special_tokens=False).ids or aliases.intersection(ids):
            raise ValueError("Teacher tokenizer disagreement on a locked prompt")
        fresh.append({"row":r,"ids":ids,"limit":1024 if r["task"]=="gsm_diag" else budget})
    files = [Path(__file__),Path(prior.__file__),Path(load_path.__file__),Path(ops.__file__),Path(archives.__file__),Path(cfg["tokenizer"]),
             Path("src/drydistill/olmo_decode.py"),Path("src/drydistill/olmo_rope.py"),Path("src/drydistill/generation.py"),
             Path("src/drydistill/code_test.py"),prior.PLAN,prior.REPORT/"scores.json",*sources,*old,*locked]
    p = {"sources":{str(x):sha(x) for x in set(files)},"parameters":7_298_011_136,"settings":cfg,
         "blind":fresh,"bootstrap":[10_000,SEED],"archive_fit_cases":selected,"guards":protected,
         "prior_strict_paired_point":prior_result["metrics"]["strict"]["pairwise"]["specialty"]["state16"],
         "state_depth_one_based":DEPTH,"new_tensor":KEY,"min_distinct_causal_witnesses":MIN_WITNESSES,
         "gate":"Probe one Math3.1 depth-24 transplanted state at the last token of the first identical natural prefix; use its actual greedy first action. Keep clean Code KV in both real continuations; gate needs distinct archived problems where the modified first action is different, the original clean Code replay is raw wrong, and the new clean-Code trajectory has an explicit correct final answer and actual EOS. Exclude prior 40 fresh problems entirely. Do not build from fewer than three qualifying cases.",
         "fit":"Only after the causal gate: use the following query projection (block25 one-based) on each qualifying preceding position, derive a local VJP of the successful alternate-minus-original logit margin against that query. Project last-row Q inputs away from real passing-program and continuing-math input states. Solve the smallest ridge adjustment to promote alternate actions, with matched physically stored BF16 dose in a guard-preserving permuted control. Stock autonomous decoding and untouched original EOS at deployment."}
    REPORT.mkdir(parents=True,exist_ok=True)
    write_json(PLAN,p)
    print("locked",sha(PLAN),"fit candidates",len(selected),"fresh",len(fresh),flush=True)
    return p


@torch.inference_mode()
def causal_gate():
    p = checked()
    if GATE.exists():
        raise FileExistsError(GATE)
    trials = p["archive_fit_cases"]
    if not trials:
        write_json(GATE,{"plan_sha256":sha(PLAN),"number_of_witnesses":0,"constructible":False,"rows":[]})
        return
    donor = load_path.load("math31")
    vectors = {}
    with olmo_layer_rope(donor):
        for x in trials:
            states,_ = prior.collect(donor,x)
            vectors[x["row"]["id"]] = states[DEPTH]
    del donor
    torch.cuda.empty_cache()
    code = load_path.load("code31")
    tokenizer = Tokenizer.from_file(p["settings"]["tokenizer"])
    stops = p["settings"]["stops"]
    next_ids, local = {}, {}
    with olmo_layer_rope(code),decoder_layer_rope():
        for x in trials:
            id_ = x["row"]["id"]
            original = prior.prefill(code,x,cache=False).logits
            patched = prior.prefill(code,x,vectors[id_],depth=DEPTH,cache=False).logits
            action = int(patched.argmax())
            if action not in stops:
                next_ids[id_] = action
            local[id_] = {"code":prior.pairs(original,x),"state24":prior.pairs(patched,x)}
        eligible = [x for x in trials if x["row"]["id"] in next_ids]
        context = ((max(len(x["ids"])+x["limit"]-x["split"] for x in trials)+63)//64)*64
        decoder = Decoder(code,batch=16,context=context)
        preflight = decoder.verify(trials[0]["ids"][:48])
        if not all(preflight["top1"]):
            raise ValueError("Native decoder failed top-1 preflight")
        original = prior.decode_batches(code,decoder,tokenizer,eligible,{},stops,"code_replay",{})
        changed = prior.decode_batches(code,decoder,tokenizer,eligible,{},stops,"first_token_only",next_ids)
    witnesses = []
    for a,b in zip(original,changed,strict=True):
        if a["id"]!=b["id"]:
            raise ValueError("Different causal branch rows")
        if a["first_token"]!=b["first_token"] and not a["raw"] and b["strict"]:
            witnesses.append(a["id"])
    RAW.mkdir(parents=True,exist_ok=True)
    raw = RAW/"gate_trajectories.json"
    write_json(raw,{"plan_sha256":sha(PLAN),"original":original,"alternate":changed})
    receipt = {"plan_sha256":sha(PLAN),"trajectory_sha256":sha(raw),"preflight":preflight,"local":local,
               "number_of_witnesses":len(witnesses),"witness_ids":witnesses,"constructible":len(witnesses)>=MIN_WITNESSES,
               "rows":[{"id":a["id"],"first_original":a["first_token"],"first_alternate":b["first_token"],
                        "original_raw":a["raw"],"original_strict":a["strict"],"alternate_raw":b["raw"],"alternate_strict":b["strict"],
                        "original_finish":a["finish"],"alternate_finish":b["finish"]} for a,b in zip(original,changed,strict=True)]}
    write_json(GATE,receipt)
    print("causal gate",len(witnesses),witnesses,receipt["constructible"],sha(GATE),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("freeze","gate"))
    args=parser.parse_args()
    (freeze if args.action=="freeze" else causal_gate)()
