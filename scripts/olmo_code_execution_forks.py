"""Fit an equal-size Math3.1 readout on verified Code3.1 execution forks."""

import argparse
import json
import re
import time
from collections import Counter
from fractions import Fraction
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file
from tokenizers import Tokenizer

from drydistill.generation import early_stop, prompt, score
from drydistill.generation_report import bootstrap
from drydistill.olmo_decode import Decoder, decoder_layer_rope
from drydistill.olmo_rope import olmo_layer_rope
from scripts import audit_math500_teacher_complementarity as m500
from scripts import olmo_code_revision_branch_preference as physical
from scripts import olmo_math_code_middle_transport as previous
from scripts import tf_opd_code31_reference as pools
from scripts.ifeval_run import REPORTS, sha, verify, write_json
from scripts.math_rollout_transfer import WitnessTokenizer


REPORT = REPORTS / "olmo_code_execution_forks"
WORK = Path("results/ifeval_fusion/olmo_code_execution_forks")
CACHE = Path("/tmp/dry_disutil_20261218/olmo_code_execution_forks")
PLAN, FIT = REPORT / "plan.json", REPORT / "fit.json"
MODELS = {"math31": m500.MODELS["math31"], "code31": m500.MODELS["code31"],
          "repair": CACHE / "repair", "control": CACHE / "control"}
SEED = 20261219
KEY = "lm_head.weight"
CAP = 0.90
HEAD = re.compile(r"^\s*def ([A-Za-z_]\w*)\([^\n]*?\)\s*(?:->[^:\n]+)?\s*:", re.M)
BODY_TOKEN = re.compile(r"[0-9A-Za-z_+*/<>=!%&|\[\]-]")


TRAIN = (
    ("last_negative_run(xs)", "Return the length of the last contiguous run of negative integers, or zero when there is no such run.", "next((sum(1 for _ in g) for keep,g in __import__('itertools').groupby(reversed(xs),key=lambda x:x<0) if keep),0)", ("[-1,-2,1,-3,2]",1),("[-1,-2,4]",2),("[0,3]",0)),
    ("prune_stale_reads(rows,t)", "Keep the distinct names whose latest timestamp is at least t. Return them in lexicographic order.", "sorted({name for name,z in rows if z>=t})", ("[('p',1),('q',3),('p',4)],3",["p","q"]),("[('p',0)],1",[]),("[],0",[])),
    ("remaining_tabs(xs,capacity)", "Starting from zero open tabs, apply each possibly negative event, clamping after every event to the closed interval from zero to capacity. Return final open tabs.", "__import__('functools').reduce(lambda n,x:min(capacity,max(0,n+x)),xs,0)", ("[8,-2,-9,3],5",3),("[-2,4],2",2),("[],10",0)),
    ("refill_batch(xs,k)", "Return the sums of full batches of k values from index zero. Ignore the last batch if it is short.", "[sum(xs[i:i+k]) for i in range(0,len(xs)-k+1,k)]", ("[2,4,1,5,9],2",[6,6]),("[7],2",[]),("[],1",[])),
    ("paired_remainders(seq,m)", "Count pairs of distinct indices i less than j whose values have the same remainder modulo m.", "sum(x%m==y%m for i,x in enumerate(seq) for y in seq[i+1:])", ("[4,-1,2,5],3",3),("[1,6,11],5",3),("[],1",0)),
    ("run_minimums(values)", "For each position return the smallest value seen up to and including that position, as a list.", "[min(values[:i+1]) for i in range(len(values))]", ("[5,-1,7,-3]",[5,-1,-1,-3]),("[]",[]),("[3,3]",[3,3])),
    ("strided_receipts(xs,k)", "Group zero-based indices by their remainder modulo k. Return the maximum from each nonempty group in ascending remainder order.", "[max(xs[i::k]) for i in range(min(k,len(xs)))]", ("[9,1,5,7,4],2",[9,7]),("[2,3],4",[2,3]),("[],2",[])),
    ("gap_keys(a,b)", "Return sorted keys present in both dictionaries whose integer values differ by two or more.", "sorted(k for k in a.keys()&b.keys() if abs(a[k]-b[k])>=2)", ("{'x':3,'y':0},{'x':1,'y':1,'z':5}",["x"]),("{},{'a':0}",[]),("{'p':-1},{'p':1}",["p"])),
    ("unbroken_kinds(labels)", "Return the distinct labels that occur in exactly one maximal contiguous run, ordered by first occurrence.", "[x for x in dict.fromkeys(labels) if sum(y==x and (i==0 or labels[i-1]!=x) for i,y in enumerate(labels))==1]", ("['a','a','b','a','c','c']",["b","c"]),("[]",[]),("['p','q','p']",["q"])),
    ("floor_path(xs,floor)", "Starting from the integer floor, add each signed change. Replace a value below floor with floor after every change. Return the final value.", "__import__('functools').reduce(lambda a,b:max(floor,a+b),xs,floor)", ("[-4,5,-2],10",13),("[],7",7),("[-9],-2",-2)),
    ("reverse_odd_chunks(text,k)", "Split the string into chunks of k characters. Reverse chunks at odd zero-based chunk indices, including the final short chunk if it is odd.", "''.join(text[i:i+k][::-1] if (i//k)%2 else text[i:i+k] for i in range(0,len(text),k))", ("'abcdefghi',3","abcfedghi"),("'abcdefg',4","abcdgfe"),("'a',2","a")),
    ("integer_between(x,y)", "Return the number of integers strictly between the two arguments, regardless of their order.", "max(0,abs(x-y)-1)", ("7,3",3),("-1,-1",0),("-2,2",3)),
)

BLIND = (
    ("ends_on_peak(xs)", "Return all indices that end a contiguous nonincreasing segment. An index ends the segment if the next value is greater or no next value exists.", "[i for i,x in enumerate(xs) if i==len(xs)-1 or xs[i+1]>x]", ("[5,5,2,8,4]",[2,4]),("[]",[]),("[1,2,3]",[0,1,2])),
    ("labeled_flips(pairs)", "For each name, count adjacent changes in its integer values when considering only pairs with that name. Include names with zero changes.", "{n:sum(a!=b for a,b in zip(v,v[1:])) for n in {k for k,_ in pairs} if (v:=[w for k,w in pairs if k==n])}", ("[('a',1),('b',2),('a',3),('b',2)]",{"a":1,"b":0}),("[]",{}),("[('c',3),('c',2),('c',2),('c',3)]",{"c":2})),
    ("bracket_perimeter(intervals)", "Sum lengths of the union of inclusive integer intervals, counting each covered integer once. The intervals may overlap.", "len({i for a,b in intervals for i in range(a,b+1)})", ("[(1,3),(3,5),(8,9)]",7),("[(2,2),(2,2)]",1),("[]",0)),
    ("compressed_key_turns(values)", "For each consecutive group of equal integers, append its value if the group length is odd. Preserve group order.", "[x for x,g in __import__('itertools').groupby(values) if sum(1 for _ in g)%2]", ("[2,2,3,3,3,2]",[3,2]),("[]",[]),("[0,0]",[])),
    ("eligible_scaled_sum(xs,limit)", "Return the sum of each x times its zero-based index, restricted to entries whose scaled product is no greater than limit.", "sum(i*x for i,x in enumerate(xs) if i*x<=limit)", ("[7,-2,3,4],6",4),("[0,2,6],-1",0),("[],1",0)),
    ("centered_tile_widths(xs)", "Return consecutive differences after sorting unique integers. Use a list of lengths in ascending position order.", "[b-a for a,b in zip(sorted(set(xs)),sorted(set(xs))[1:])]", ("[9,1,4,4]",[3,5]),("[-1,-1]",[]),("[]",[])),
    ("groups_with_zero(xs)", "Split into maximal consecutive nonzero blocks and return the sums of those blocks that contain both a positive and a negative item.", "[sum(v) for keep,g in __import__('itertools').groupby(xs,key=bool) if keep and min((v:=list(g)))<0<max(v)]", ("[1,-2,0,5,0,-3,2]",[-1,-1]),("[1,2]",[]),("[]",[])),
    ("local_caps(names,caps)", "Read the ordered names and return names that do not exceed their own occurrence cap. Use a cap of zero for absent names.", "[x for i,x in enumerate(names) if names[:i+1].count(x)<=caps.get(x,0)]", ("['p','q','p','p'],{'p':2}",["p","p"]),("['r'],{}",[]),("[],{'c':4}",[])),
    ("grade_turn(xs)", "Return positive, negative, or flat according to the sign of the sum of the odd-indexed entries minus the sum of the even-indexed entries.", "('positive' if n>0 else 'negative' if n<0 else 'flat') if (n:=sum(xs[1::2])-sum(xs[::2])) else 'flat'", ("[1,4,2]","positive"),("[2,1]","negative"),("[]","flat")),
    ("histogram_intersection(a,b)", "Return the multiset intersection as a sorted list, preserving the minimum multiplicity of each integer.", "sorted((__import__('collections').Counter(a)&__import__('collections').Counter(b)).elements())", ("[4,4,2],[4,2,2]",[2,4]),("[1],[2]",[]),("[-1,-1],[-1,-1,-1]",[-1,-1])),
    ("strictly_broken_segments(xs)", "Return the number of nonempty maximal strictly increasing index segments, splitting whenever the next value is less than or equal to the last.", "int(bool(xs))+sum(a>=b for a,b in zip(xs,xs[1:]))", ("[1,3,3,4,2]",3),("[]",0),("[2,2,2]",3)),
    ("mismatched_band_count(a,b,k)", "Count paired positions where the two integers differ in absolute value by more than k. Ignore any unmatched tail.", "sum(abs(x-y)>k for x,y in zip(a,b))", ("[2,5,10],[0,5,7],2",1),("[4],[],0",0),("[-2],[2],3",1)),
    ("first_gap_boundary(xs,k)", "Return the index of the first value separated from its predecessor by at least k in absolute value. Return minus one if absent.", "next((i for i in range(1,len(xs)) if abs(xs[i]-xs[i-1])>=k),-1)", ("[8,7,2,1],5",2),("[1,1],0",1),("[],1",-1)),
    ("surviving_counters(names,baseline)", "Return a new dictionary adding one for every occurrence in names to each baseline count. Remove all keys whose final count is not positive.", "{k:v for k in set(names)|baseline.keys() if (v:=baseline.get(k,0)+names.count(k))>0}", ("['a','a','b'],{'a':-1,'c':0}",{"a":1,"b":1}),("[],{'x':2,'z':-2}",{"x":2}),("['r'],{}",{"r":1})),
    ("extract_inner_digits(text)", "Return the digit characters from every substring enclosed by a consecutive opening and closing square bracket, in left to right order.", "''.join(c for block in __import__('re').findall(r'\\[([^\\[\\]]*)\\]',text) for c in block if c.isdigit())", ("'t1[a2b3]x[45]'","2345"),("'99'",""),("'[[6]]7'","6")),
    ("alternation_lengths(xs)", "Split into maximal runs where consecutive numbers differ in parity. Return the length of every run in input order.", "[b-a for a,b in zip([0]+[i for i in range(1,len(xs)) if xs[i]%2==xs[i-1]%2],[i for i in range(1,len(xs)) if xs[i]%2==xs[i-1]%2]+[len(xs)])] if xs else []", ("[2,1,4,6,7,9]",[3,2,1]),("[]",[]),("[3,5]",[1,1])),
)


def pack_code(rows,settings,tok):
    cases = []
    for row in rows:
        for form in ("natural","signed"):
            item = row | {"id":f"{row['id']}-{form}","program_id":row["id"],"form":form}
            if form=="signed":
                item = item | {"task":"humaneval","question":"# "+row["question"]+"\n"+row["signature"]+"\n"}
            text,limit = prompt(item,settings)
            cases.append({"row":item,"input":tok.encode(text,add_special_tokens=False).ids,"limit":limit})
    return cases


def authored(items,split):
    for row in physical.paired.authored(items,split):
        yield row | {"signature":row["reference"].splitlines()[0]}


def read(path):
    return json.loads(path.read_text())


def lock():
    if PLAN.exists():
        return checked()
    history, archives, settings = previous.sources()
    files = [Path(__file__),Path(previous.__file__),Path(physical.__file__),Path(m500.__file__),
             Path(pools.__file__),Path("src/drydistill/generation.py"),Path("src/drydistill/code_test.py"),
             Path("src/drydistill/olmo_decode.py"),Path("src/drydistill/olmo_rope.py"),m500.DATA,*archives]
    verify(m500.DATA,m500.DATA_SHA256)
    blocked, prior = pools.banned_rows()
    more = list(REPORTS.glob("*/plan.json"))
    for path in more:
        if path!=PLAN:
            blocked.extend(pools.row_fields(read(path)))
    blocked.extend(c["row"]["question"] for _,c,_,_ in history)
    train = pools.take("execution-forks-train",authored(TRAIN,"execfit"),12,blocked,check_ref=True)
    blocked.extend(x["question"] for x in train)
    code = pools.take("execution-forks-blind",authored(BLIND,"execblind"),16,blocked,check_ref=True)
    blocked.extend(x["question"] for x in code)
    math_set = []
    for line in m500.DATA.read_text().splitlines():
        m = json.loads(line)
        ans = m["answer"].strip()
        box = m500.REFERENCE_BOX.match(m["solution"],m["solution"].rfind(r"\boxed{"))
        if m["level"] in (3,4,5) and m500.LABEL.fullmatch(ans) and box and Fraction(
              box.group("value").replace(",",""))==Fraction(ans.replace(",","")):
            math_set.append({"id":m["unique_id"],"task":"gsm_diag","question":m["problem"],"answer":ans})
    math = pools.take("execution-forks-math",math_set,24,blocked)
    tokenizers = {name:Tokenizer.from_file(str(MODELS[name]/"tokenizer.json")) for name in ("math31","code31")}
    aliases = {i for i in range(100_278) if tokenizers["math31"].id_to_token(i)!=tokenizers["code31"].id_to_token(i)}
    if len(aliases)!=11:
        raise ValueError("Different reserved token coordinates")
    tok = tokenizers["code31"]
    settings = settings | {"batch_size":12,"tokenizer":str(MODELS["code31"]/"tokenizer.json")}
    tr = pack_code(train,settings,tok)
    ev = pack_code(code,settings,tok)
    for row in math:
        text,_ = prompt(row,settings)
        ev.append({"row":row,"input":tok.encode(text,add_special_tokens=False).ids,"limit":1536})
    for item in tr+ev:
        text,_ = prompt(item["row"],settings)
        if item["input"]!=tokenizers["math31"].encode(text,add_special_tokens=False).ids or aliases.intersection(item["input"]):
            raise ValueError(f"Input coordinates differ for {item['row']['id']}")
    files += prior+[p for p in more if p!=PLAN]+[MODELS[x]/"tokenizer.json" for x in tokenizers]
    plan = {"files":{str(path):sha(path) for path in sorted(set(files))},"training_cases":tr,"blind":ev,"settings":settings,
            "reserved_aliases":sorted(aliases),"dose_cap":CAP,"target_margin":0.75,
            "selection":"Deduplicate archived Math-fail / Code-pass; then fixed new training rollouts; admit only Code-native winners and independently rerunning a single Math top-1 mutation that causes true execution failure. Up to one entry and two body events per problem group and at most 12 total. If exclusive wins are under supported, verified mutation within shared success has lower priority.",
            "admission":"Mean of both code formats and strict math equally weighted by domain; repair primary over best teacher and same row/dose control, positive lower bound over per-resample best teacher, protection of Math3.1 strict math count.",
            "rank_constraint":"Existing lm_head rows only, with mathematical and common code guard states projected out; control in the same guard null and additionally orthogonal to the fork states, row-by-row actual BF16 square match"}
    REPORT.mkdir(parents=True,exist_ok=True)
    write_json(PLAN,plan)
    print(sha(PLAN),len(tr),len(ev),flush=True)
    return plan


def checked():
    plan=read(PLAN)
    for name,digest in plan["files"].items():
        verify(Path(name),digest)
    return plan


def manifest(role):
    return MODELS[role]/("source.json" if role in ("math31","code31") else "fusion.json")


def raw(stage,role):
    return WORK/f"{stage}_{role}.json"


@torch.inference_mode()
def run(stage,role):
    plan=checked()
    out=raw(stage,role)
    if out.exists():
        raise FileExistsError(out)
    if role in ("repair","control"):
        spec=read(manifest(role))
        verify(PLAN,spec["plan_sha256"])
        verify(FIT,spec["fit_sha256"])
    previous.MODELS={**previous.MODELS,**MODELS}
    model=previous.model(role)
    settings=plan["settings"]
    direct=Tokenizer.from_file(settings["tokenizer"])
    witness=WitnessTokenizer(direct)
    cases=plan["blind" if stage=="blind" else "training_cases"]
    items=[(x["row"],x["input"],x["limit"]) for x in cases]
    context=((max(len(ids)+limit for _,ids,limit in items)+63)//64)*64
    rows=[]
    start=time.perf_counter()
    with decoder_layer_rope():
        dec=Decoder(model,batch=settings["batch_size"],context=context)
        check=dec.verify(items[0][1][:40])
        for row,text,n,finish in dec.generate(items,settings["stops"],witness,
                        lambda r,t: r["task"]!="gsm_diag" and early_stop(r,t)):
            if len(witness.ids)!=n or direct.decode(list(witness.ids),skip_special_tokens=False)!=text:
                raise ValueError("Token witness differs from the exact generation")
            out_row={"id":row["id"],"task":row["task"],"generated":list(witness.ids),"text":text,"finish":finish} | score(row,text)
            if row["task"]=="gsm_diag":
                out_row["strict"]=finish=="eos" and m500.explicit_answer(text,True)==Fraction(row["answer"].replace(",",""))
            rows.append(out_row)
    if not all(check["top1"]) or {x["id"] for x in rows}!={x["row"]["id"] for x in cases} or len(rows)!=len(cases):
        raise ValueError("Unverified generation, or incomplete case coverage")
    WORK.mkdir(parents=True,exist_ok=True)
    write_json(out,{"plan_sha256":sha(PLAN),"checkpoint_sha256":sha(manifest(role)),"rows":rows,
                    "preflight":check,"seconds":time.perf_counter()-start})
    print(stage,role,len(rows),sha(out),flush=True)


def recorded(stage,role):
    return previous.records(raw(stage,role),PLAN,manifest(role),"plan_sha256","checkpoint_sha256")


def choose_episodes(plan):
    history,_,_=previous.sources()
    code=recorded("train","code31")
    math=recorded("train","math31")
    old=[(c,a,b) for _,c,a,b in history]
    fresh=[(c,code[c["row"]["id"]],math[c["row"]["id"]]) for c in plan["training_cases"]]
    seen=set()
    code_paths, guards=[],[]
    for case,a,b in fresh+old:
        task=case["row"]["task"]
        key=(task,pools.diag.words(case["row"]["question"]))
        if key in seen:
            continue
        seen.add(key)
        if set(plan["reserved_aliases"]).intersection(case["input"]+a["generated"]+b["generated"]):
            continue
        if task in ("mbpp_diag","humaneval") and a["correct"] and a["finish"]!="length":
            code_paths.append((case,a,b))
        if b["correct"] and b["finish"]!="length":
            guards.append((case,b))
    code_paths.sort(key=lambda row:(bool(row[2]["correct"]),previous.hash_key("exec-fork",row[0]["row"]["id"])))
    guard_groups=[sorted((x for x in guards if (x[0]["row"]["task"]=="gsm_diag")==is_math),
                         key=lambda x:previous.hash_key("exec-guard",x[0]["row"]["id"]))[:limit]
                  for is_math,limit in ((True,8),(False,6))]
    return code_paths[:15],guard_groups


def states(model,ids):
    return model.model(torch.tensor([ids],device=model.device),use_cache=False).last_hidden_state[0]


def code_window(tok,row,gen):
    text=tok.decode(gen,skip_special_tokens=False)
    offset=[len(tok.decode(gen[:i],skip_special_tokens=False)) for i in range(len(gen)+1)]
    match=HEAD.search(text) if row["task"]=="mbpp_diag" else None
    if row["task"]=="mbpp_diag" and match is None:
        return {}
    start,end=(match.start(),match.end()) if match else (0,0)
    indices={}
    stop=re.search(r"\n(?:assert |# Example|if __name__|print\(|```)",text)
    end_program=stop.start() if stop else len(text)
    for i,(a,b) in enumerate(zip(offset,offset[1:])):
        if b>start and a<end and match:
            indices[i]="entry"
        elif a>=end and b<=end_program and BODY_TOKEN.search(text[a:b]):
            indices[i]="body"
    return indices


def probe(model,plan,tok,paths):
    pending=[]
    replay_tokens=0
    replay_sequences=0
    for case,donor,anchor in paths:
        row,ids,gen=case["row"],case["input"],donor["generated"]
        loc=code_window(tok,row,gen)
        if not loc or not score(row,donor["text"])["correct"]:
            continue
        positions=list(loc)
        hidden=states(model,ids+gen)[[len(ids)+i-1 for i in positions]]
        replay_tokens+=len(ids)+len(gen)
        replay_sequences+=1
        logits=model.lm_head(hidden).float()
        bad=logits.argmax(-1).tolist()
        good=[gen[i] for i in positions]
        for j,i in enumerate(positions):
            a,b=good[j],bad[j]
            margin=float(logits[j,a]-logits[j,b])
            if a==b or b in plan["reserved_aliases"] or b in plan["settings"]["stops"] or not -8.0<=margin<=-0.125:
                continue
            mutate=tok.decode(gen[:i]+[b]+gen[i+1:],skip_special_tokens=False)
            test=score(row,mutate)
            verdict=test["verdict"]
            if verdict in ("wrong","exception") or (loc[i]=="entry" and verdict=="syntax"):
                pending.append({"id":row["id"],"program":row.get("program_id",row["id"]),"form":row.get("form","archive"),
                                "forced_prefix":ids+gen[:i],"step":i,"winner":a,"loser":b,"winner_text":tok.decode([a]),
                                "loser_text":tok.decode([b]),"stage":loc[i],"margin_screen":margin,
                                "mutant_verdict":verdict,"math_passes":bool(anchor["correct"]),
                                "math_native_stop":anchor["finish"]})
    return pending,replay_tokens,replay_sequences


def frozen_events(pending):
    selected=[]
    per=Counter()
    used=set()
    for x in sorted(pending,key=lambda x:(x["math_passes"],x["stage"]!="body",abs(x["margin_screen"]),x["id"],x["step"])):
        pair=(x["program"],x["stage"])
        species=(x["winner"],x["loser"])
        if per[pair]>=(2 if x["stage"]=="body" else 1) or species in used:
            continue
        selected.append(x)
        per[pair]+=1
        used.add(species)
        if len(selected)==12:
            break
    if len(selected)<3 or len({x["program"] for x in selected})<2 or not any(x["stage"]=="body" for x in selected):
        raise ValueError(f"Only {len(selected)} eligible independent execution differences")
    return selected


def actual(anchor,delta,scale):
    value=(anchor.float()+delta*scale).bfloat16()
    return value,(value.float()-anchor.float()).square().sum(1,dtype=torch.float64)


def matched(anchor,delta,wanted):
    lo=torch.zeros_like(wanted,dtype=torch.float32)[:,None]
    hi=torch.full_like(lo,4.)
    for _ in range(24):
        step=(lo+hi)/2
        _,dose=actual(anchor,delta,step)
        less=(dose<wanted)[:,None]
        lo,hi=torch.where(less,step,lo),torch.where(less,hi,step)
    return actual(anchor,delta,(lo+hi)/2)


def project(vectors,basis):
    return vectors-(vectors@basis.T)@basis


def row_basis(vectors):
    _,s,v=torch.linalg.svd(vectors,full_matrices=False)
    return v[s>s[0]*1e-5]


@torch.inference_mode()
def fit():
    plan=checked()
    tok=Tokenizer.from_file(plan["settings"]["tokenizer"])
    paths,groups=choose_episodes(plan)
    previous.MODELS={**previous.MODELS,**MODELS}
    model=previous.model("math31")
    with olmo_layer_rope(model):
        proposed,replay_tokens,replay_sequences=probe(model,plan,tok,paths)
        frozen=frozen_events(proposed)
        guard=[]
        for group in groups:
            captures=[]
            for case,archive in group:
                ids,gen=case["input"],archive["generated"]
                chosen=sorted(set(np.linspace(0,len(gen),16,dtype=int).tolist()))
                captures.append(states(model,ids+gen)[[len(ids)+i-1 for i in chosen]])
            guard.append(torch.cat(captures))
        hidden=torch.stack([states(model,x["forced_prefix"])[-1] for x in frozen])
    baseline=model.lm_head(hidden).float()
    rows=sorted({x[k] for x in frozen for k in ("winner","loser")})
    incidence=torch.zeros(len(frozen),len(rows),device=model.device)
    a,b=([x[k] for x in frozen] for k in ("winner","loser"))
    for i,(win,lose) in enumerate(zip(a,b,strict=True)):
        incidence[i,rows.index(win)]=1
        incidence[i,rows.index(lose)]=-1
    by=torch.arange(len(frozen),device=model.device)
    margins=baseline[by,a]-baseline[by,b]
    G=row_basis(torch.cat(guard).float())
    x=project(hidden.float(),G)
    gram=(x@x.T)*(incidence@incidence.T)
    ridge=0.005*gram.diag().mean()
    coefficients=torch.linalg.solve(gram+ridge*torch.eye(len(gram),device=model.device),0.75-margins)
    directed=incidence.T@(x*coefficients[:,None])
    directed*=min(1.,CAP/float(directed.norm()))
    frozen_head=model.lm_head.weight
    anchor=frozen_head[rows]
    edit,dose=actual(anchor,directed,1.)
    orth=torch.Generator().manual_seed(SEED)
    shuffled=torch.randn(directed.shape,generator=orth).to(model.device)
    shuffled=project(project(shuffled,G),row_basis(x))
    shuffled=shuffled/shuffled.norm(dim=1,keepdim=True)*directed.norm(dim=1,keepdim=True)
    placebo,placebo_dose=matched(anchor,shuffled,dose)
    if bool((dose<=0).any()) or float(((dose-placebo_dose).abs()/dose).max())>0.001:
        raise ValueError("Actual per-row BF16 dose could not be matched")
    CACHE.mkdir(parents=True,exist_ok=True)
    edits={}
    anchor_guard=[model.lm_head(h).argmax(-1) for h in guard]
    for role,new,energy in (("repair",edit,dose),("control",placebo,placebo_dose)):
        frozen_head[rows]=new
        updated=model.lm_head(hidden).float()
        choose=updated.argmax(-1)
        file=CACHE/f"{role}_down.safetensors"
        save_file({KEY:frozen_head.cpu()},file)
        edits[role]={"sha256":sha(file),"bf16_squared_displacement":float(energy.sum()),
                     "dose_rows":energy.tolist(),"fork_margin":(updated[by,a]-updated[by,b]).tolist(),
                     "target_top1":(choose==torch.tensor(a,device=model.device)).tolist(),
                     "guard_top1_changed":[int((model.lm_head(g).argmax(-1)!=t).sum()) for g,t in zip(guard,anchor_guard,strict=True)]}
    fit_tokens={
        "candidate_code_replay":replay_tokens,
        "candidate_code_replay_sequences":replay_sequences,
        "guard_replay":sum(len(c["input"])+len(e["generated"]) for group in groups for c,e in group),
        "exact_selected_forks":sum(len(e["forced_prefix"]) for e in frozen),
        "guard_positions":[len(g) for g in guard],
    }
    fit={"plan_sha256":sha(PLAN),"edits":edits,"rows":rows,"events":frozen,"eligible":len(proposed),
         "baseline_margin":margins.tolist(),"baseline_target_top1":(baseline.argmax(-1)==torch.tensor(a,device=model.device)).tolist(),
         "fit_tokens":fit_tokens,"fresh_rollouts":{r:{"rows":len(plan["training_cases"]),
             "prompts":sum(len(x["input"]) for x in plan["training_cases"]),
             "generated":sum(len(x["generated"]) for x in recorded("train",r).values())} for r in ("code31","math31")},
         "matrix":"Existing native lm_head","model_vjps":0}
    write_json(FIT,fit)
    print(len(proposed),len(frozen),rows,fit_tokens,{r:(v["bf16_squared_displacement"],v["target_top1"],v["guard_top1_changed"]) for r,v in edits.items()},flush=True)


def export():
    physical.REPORT,physical.CACHE,physical.PLAN,physical.FIT,physical.KEYS=REPORT,CACHE,PLAN,FIT,{0:KEY}
    physical.paired.MODELS={**physical.paired.MODELS,"new":MODELS["math31"]}
    physical.export()


def summarize():
    plan=checked()
    roles=tuple(MODELS)
    arms={r:recorded("blind",r) for r in roles}
    groups={k:[x["row"] for x in plan["blind"] if x["row"].get("form","math")==k] for k in ("math","natural","signed")}
    score_map={"math":"strict","natural":"correct","signed":"correct"}
    values={k:np.asarray([[arm[row["id"]][score_map[k]] for row in group] for arm in arms.values()],dtype=float)
            for k,group in groups.items()}
    joint=(values["natural"]+values["signed"])/2
    point,draws=bootstrap({"math":values["math"],"joint_code":joint},10_000,SEED)
    point["primary"],draws["primary"]=point.pop("specialty"),draws.pop("specialty")
    for form in ("natural","signed"):
        fp,fd=bootstrap({form:values[form]},10_000,SEED)
        point[form],draws[form]=fp[form],fd[form]
    comparisons={}
    for k,y in point.items():
        sample=draws[k]
        p=lambda diff,trial:{"point_pp":float(diff),"paired_95_pp":np.quantile(trial,[.025,.975]).tolist()}
        comparisons[k]={role:p(y[2]-y[i],sample[2]-sample[i]) for i,role in enumerate(roles) if i!=2}
        comparisons[k]["best_teacher"]=p(y[2]-y[:2].max(),sample[2]-sample[:2].max(0))
    out={"plan_sha256":sha(PLAN),"fit_sha256":sha(FIT),"records":{r:sha(raw("blind",r)) for r in roles},
         "counts":{k:dict(zip(roles,y.sum(1).astype(int).tolist(),strict=True)) for k,y in values.items()},
         "raw_math_counts":{r:sum(a[x["id"]]["correct"] for x in groups["math"]) for r,a in arms.items()},
         "rates":{k:dict(zip(roles,y.tolist(),strict=True)) for k,y in point.items()},
         "paired":comparisons,"admitted":comparisons["primary"]["best_teacher"]["paired_95_pp"][0]>0
                and comparisons["primary"]["control"]["point_pp"]>0 and point["math"][2]>=point["math"][0]}
    write_json(REPORT/"scores.json",out)
    print(out,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("freeze","train","fit","export","blind","score"))
    p.add_argument("--role",choices=tuple(MODELS))
    a=p.parse_args()
    if a.action=="freeze":
        lock()
    elif a.action=="fit":
        fit()
    elif a.action=="export":
        export()
    elif a.action=="score":
        summarize()
    elif a.role and (a.action=="blind" or a.role in ("math31","code31")):
        run(a.action,a.role)
    else:
        p.error("Specify a role valid for the selected phase")
