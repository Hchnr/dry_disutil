"""Transport natural stopping from Code3.1 onto the Code/IF equal midpoint."""

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM

from drydistill.fusion_export import Weights, _serialize, finalize
from drydistill.generation import early_stop, prompt, score
from drydistill.generation_report import bootstrap
from drydistill.olmo_decode import Decoder, decoder_layer_rope
from drydistill.olmo_rope import olmo_layer_rope
from scripts import ifeval_run as instruction
from scripts import olmo_code_execution_forks as solvers
from scripts import olmo_math_code_middle_transport as archives
from scripts import tf_opd_code31_reference as pools
from scripts.ifeval_run import REPORTS, sha, verify, write_json
from scripts.math_rollout_transfer import WitnessTokenizer


REPORT = REPORTS / "olmo_code_if_stopping_guard"
WORK = Path("results/ifeval_fusion/olmo_code_if_stopping_guard")
CACHE = Path("/tmp/dry_disutil_20261218/olmo_code_if_stopping_guard")
PLAN, FIT = REPORT/"plan.json", REPORT/"fit.json"
SOURCE = Path("results/ifeval_fusion/anchor_layer_rope/ifeval/olmo-if")
IFCFG = Path("configs/ifeval_direct_diag.json")
MODELS = {"code31":Path("data/models/olmo-code31"),"instruction":Path("data/models/olmo-if"),
          "midpoint":CACHE/"midpoint","repair":CACHE/"repair","control":CACHE/"control"}
TOTAL = 7_298_011_136
CAP = 0.30
SEED = 20261219
STOPS = (100257,100265)

PROGRAMS=(
    ("harbor_weights(weights,k)", "Return how many prefix sums of the integer list are at least k. Count nonempty prefixes only.", "sum(sum(weights[:i])>=k for i in range(1,len(weights)+1))", ("[2,-1,4],2",2),("[],0",0),("[-1,-2],0",0)),
    ("lexical_widths(names)", "Return names whose lengths occur only once in the input. Retain their order.", "[x for x in names if sum(len(x)==len(y) for y in names)==1]", ("['a','foo','bar','bb']",["a","bb"]),("[]",[]),("['x','x']",[])),
    ("shelf_holes(low,high,used)", "Return sorted integers in the inclusive interval from low to high that do not occur in used.", "sorted(set(range(low,high+1))-set(used))", ("2,7,[1,2,4,4,7]",[3,5,6]),("2,2,[]",[2]),("3,2,[]",[])),
    ("rarest_shared_value(a,b)", "Among integers present in both lists choose the one with smallest combined count, breaking ties by smaller value. Return None if there is no shared integer.", "min(set(a)&set(b),key=lambda x:(a.count(x)+b.count(x),x),default=None)", ("[1,1,2,3],[1,2,2,3]",3),("[8,9],[8,9]",8),("[],[1]",None)),
    ("active_rows(matrix,t)", "Count rows of arbitrary lengths with at least two values strictly larger than t.", "sum(sum(v>t for v in row)>=2 for row in matrix)", ("[[1,5,2],[4,6],[1]],2",1),("[],0",0),("[[1,1]],1",0)),
    ("terminal_plateau(xs)", "Return the common value of the final consecutive group and its length as a tuple. An empty list returns (None, 0).", "(xs[-1],next((i for i,x in enumerate(reversed(xs)) if x!=xs[-1]),len(xs))) if xs else (None,0)", ("[2,3,6,6,6]",(6,3)),("[]",(None,0)),("[8]",(8,1))),
    ("signed_values_map(records)", "Each record is a text label and an integer. Return per-label sums, including labels whose total is zero.", "{k:sum(y for x,y in records if x==k) for k,_ in records}", ("[('a',2),('a',-2),('b',3)]",{"a":0,"b":3}),("[]",{}),("[('a',-4)]",{"a":-4})),
    ("misplaced_parity(nums)", "Return the indices whose numbers do not have the same parity as their own index.", "[i for i,a in enumerate(nums) if i%2!=a%2]", ("[4,5,3,2]",[2,3]),("[]",[]),("[-3]",[0])),
    ("most_recent_peak_two(xs)", "Ignore the last position while looking for an earlier occurrence of the maximum of the entire list. Return the distance from the last position to the latest such occurrence, or zero if there is none.", "next((i for i,x in enumerate(reversed(xs)) if i and x==max(xs)),0)", ("[0,7,2,7]",2),("[9]",0),("[]",0)),
    ("groups_over_threshold(values,k,t)", "Take nonoverlapping full groups of size k from index zero. Report the number of groups whose mean exceeds t. Ignore the last partial group.", "sum(sum(values[i:i+k])>k*t for i in range(0,len(values)-k+1,k))", ("[1,3,4,6,999],2,3",1),("[],1,0",0),("[2,2],2,2",0)),
    ("packed_repeats(a,b)", "Return the items of a that occur in b, in order, retaining each item at most its number of occurrences in b.", "[x for i,x in enumerate(a) if a[:i+1].count(x)<=b.count(x)]", ("[2,1,2,4,2],[2,4,2]",[2,2,4]),("[],[8]",[]),("[4,4],[4]",[4])),
    ("jump_interval_pairs(nums,start,end)", "Return the number of adjacent pairs whose first member belongs to the closed interval start to end and whose second member lies outside it.", "sum(start<=a<=end and not start<=b<=end for a,b in zip(nums,nums[1:]))", ("[0,2,5,3,8],1,4",2),("[4],0,7",0),("[5,2,3],1,4",0)),
    ("earliest_ascii_vowel(text)", "Return the zero-based index of the first English vowel a, e, i, o or u in either case, or minus one if none exists.", "next((i for i,c in enumerate(text) if c.lower() in 'aeiou'),-1)", ("'Sky And Sea'",4),("'xyz'",-1),("'O'",0)),
    ("product_of_adjacent_nonzero(xs)", "Return the sum of the products of adjacent entries for which neither entry is zero.", "sum(a*b for a,b in zip(xs,xs[1:]) if a and b)", ("[1,2,0,3,-4]",-10),("[9]",0),("[]",0)),
    ("span_tags(names,a,b)", "Return the inclusive slice of names from the first occurrence of a to the first later occurrence of b. Return the empty list unless both exist in that order.", "names[names.index(a):next((i+1 for i,x in enumerate(names) if i>names.index(a) and x==b),names.index(a))] if a in names else []", ("['p','q','p','r'],'q','r'",["q","p","r"]),("['p','p'],'p','p'",["p","p"]),("['q','p'],'p','q'",[])),
    ("cosorted_choices(a,b)", "Sort integer pairs by their second component descending and then first component ascending. The two equal-length inputs provide corresponding first and second components.", "sorted(zip(a,b),key=lambda x:(-x[1],x[0]))", ("[3,1,2],[5,5,4]",[(1,5),(3,5),(2,4)]),("[],[]",[]),("[2],[5]",[(2,5)])),
)


def read(path):
    return json.loads(path.read_text())


def rank_group(rows,task):
    return sorted(rows,key=lambda x:archives.hash_key(f"if-stopping-{task}",str(x["id"])))


def pack(case,raw):
    inputs=case["input"]
    emitted=raw["generated"]
    s=len(inputs)-1
    n=len(emitted)
    mid=np.linspace(s,s+n-1,12,dtype=int)
    positions=sorted(set(mid.tolist()))+[s+n]
    return {"id":case["row"]["id"],"question":case["row"]["question"],"input":inputs+emitted,
            "positions":positions,"terminal":s+n,"real_finish":raw["finish"],"original_prompt_tokens":len(inputs)}


def fit_sources(rows,cfg):
    history,files,settings=archives.sources()
    code,math={},{}
    for origin,case,run,_ in history:
        if not run["correct"] or run["finish"]=="length" or len(run["generated"])<12:
            continue
        question=pools.diag.words(case["row"]["question"])
        if case["row"]["task"]=="gsm_diag" and run["finish"]=="eos":
            math.setdefault(question,pack(case,run) | {"source":origin})
        elif case["row"]["task"]=="mbpp_diag":
            code.setdefault(question,pack(case,run) | {"source":origin})
    math_rows=rank_group(math.values(),"math")
    code_rows=rank_group(code.values(),"code")
    archive=SOURCE/"rows.jsonl"
    meta=SOURCE/"done.json"
    details=read(meta)
    verify(archive,details["sha256"])
    verify(IFCFG,details["fingerprint"]["protocol_sha256"])
    tok,packed=instruction.prompts(rows,cfg["tokenizer"],cfg["generation"])
    if_lookup={row["key"]:(row,ids) for row,ids,_ in packed}
    eligible=[]
    for line in archive.read_text().splitlines():
        stopped=json.loads(line)
        key=stopped["key"]
        if not stopped["strict"] or stopped["finish"]!="eos" or key not in if_lookup:
            continue
        native=tok.encode(stopped["raw_continuation"],add_special_tokens=False).ids
        if len(native)!=stopped["generated_tokens"] or not native or tok.decode(native,skip_special_tokens=False)!=stopped["raw_continuation"]:
            continue
        source,prefix=if_lookup[key]
        row={"row":{"id":str(key),"question":source["prompt"]},"input":prefix}
        eligible.append(pack(row,{"finish":"eos","generated":native})|{"source":"old_if_diagnostic","closed_think":stopped["closed_think"]})
    guard=rank_group(eligible,"if")
    if min(len(g) for g in (math_rows,code_rows,guard))<18:
        raise ValueError(f"Insufficient sealed original rollouts: {tuple(map(len,(math_rows,code_rows,guard)))}")
    return {"math":math_rows[:12],"code":code_rows[:12],"if_guard":guard[:12]},{
        "math":math_rows[12:18],"code":code_rows[12:18],"if_guard":guard[12:18]},settings,[*files,archive,meta]


def freeze():
    if PLAN.exists():
        return checked()
    cfg=read(IFCFG)
    base,split=instruction.dataset_split(cfg["dataset"])
    develop,probe,settings,files=fit_sources(base,cfg)
    blocked,old=pools.banned_rows()
    reports=sorted(REPORTS.glob("*/plan.json"))
    for p in reports:
        blocked.extend(pools.row_fields(read(p)))
    blocked.extend(r["question"] for group in (*develop.values(),*probe.values()) for r in group)
    arithmetic=pools.take("stopping-guard-arithmetic",pools.train_rows(),24,blocked)
    blocked.extend(r["question"] for r in arithmetic)
    programs=pools.take("stopping-guard-program",solvers.authored(PROGRAMS,"stop-guard-blind"),16,blocked,check_ref=True)
    tok=Tokenizer.from_file(settings["tokenizer"])
    if_tok=Tokenizer.from_file(str(MODELS["instruction"]/"tokenizer.json"))
    if tok.get_vocab_size()!=100_278 or any(tok.id_to_token(i)!=if_tok.id_to_token(i) for i in range(100_278)):
        raise ValueError("The two teachers use distinct vocabulary rows")
    blind=[]
    for row in arithmetic+programs:
        text,budget=prompt(row,settings)
        blind.append({"row":row,"input":tok.encode(text,add_special_tokens=False).ids,"limit":budget})
    data=Path(cfg["dataset"]["path"])
    ifrows=[json.loads(x) for x in data.read_text().splitlines()]
    holdout=[r for r in ifrows if r["key"] in set(split["holdout"])]
    holdout=sorted(holdout,key=lambda x:archives.hash_key("stopping-guard-if-holdout",str(x["key"])))[:48]
    _,ifeval_prompts=instruction.prompts(holdout,cfg["tokenizer"],cfg["generation"])
    for row,encoded,limit in ifeval_prompts:
        blind.append({"row":{"id":f"if-{row['key']}","task":"ifeval","eval":row},"input":encoded,"limit":limit})
    template=Path(cfg["tokenizer"]["path"])
    refs=[Path(__file__),Path(archives.__file__),Path(solvers.__file__),Path(instruction.__file__),data,IFCFG,
          template/"tokenizer.json",template/"chat_template.jinja",Path("src/drydistill/generation.py"),
          Path("src/drydistill/olmo_decode.py"),Path("src/drydistill/olmo_rope.py"),
          *(MODELS[r]/"source.json" for r in ("code31","instruction")),
          *(MODELS[r]/"tokenizer.json" for r in ("code31","instruction")),*files,*old,*reports]
    plan={"files":{str(f):sha(f) for f in sorted(set(refs))},"develop":develop,"probe":probe,"blind":blind,
          "settings":settings,"if_protocol":cfg,"stops":list(STOPS),"bound":CAP,
          "construction":"Complete BF16 midpoint of Code3.1 and IF. Add a common vector to both existing EOS rows to fit Code3.1 aggregate stop-versus-nonstop log odds on successful Code/Math paths. IF terminal+body hidden states form a hard guard.",
          "fit":"Clip per-event target to ±2 logit. Last position weighted 3 on real EOS, equal otherwise. Relative Gram ridge 0.04. Trust-region max 0.30 Frobenius per common row vector.",
          "control":"Same shape and midpoint. Match actual BF16 squared displacement on each EOS row using a fixed random vector orthogonal to fitted code/math states and protected IF states.",
          "admission":"Primary two-task mean of raw numeric correctness and actual code execution. Above both intact teachers, unchanged midpoint and same real BF16 dose control; resample-best lower 95 percent positive; preserve code point. IFEval and balanced three-task mean are supplemental. A passing candidate still needs full original GSM8K/HumanEval and base utility before qualification."}
    REPORT.mkdir(parents=True,exist_ok=True)
    write_json(PLAN,plan)
    print(sha(PLAN),Counter(x["row"]["task"] for x in blind),flush=True)
    return plan


def checked():
    p=read(PLAN)
    for name,digest in p["files"].items():
        verify(Path(name),digest)
    return p


def receipt(role):
    return MODELS[role]/("source.json" if role in ("code31","instruction") else "fusion.json")


def model(role):
    folder=MODELS[role]
    if role in ("code31","instruction"):
        check=Weights(folder).source["weights"]
    else:
        check=read(receipt(role))["shards"]
    for name,digest in check.items():
        verify(folder/name,digest)
    net,info=AutoModelForCausalLM.from_pretrained(folder,dtype=torch.bfloat16,attn_implementation="sdpa",
        local_files_only=True,trust_remote_code=False,device_map={"":"cuda:5"},output_loading_info=True)
    if any(info.get(k) for k in ("missing_keys","unexpected_keys","mismatched_keys","error_msgs")) or sum(
            p.numel() for p in net.parameters())!=TOTAL:
        raise ValueError("Native shape or clean load differs")
    return net.eval()


def header(mode):
    return {"method":mode,"plan_sha256":sha(PLAN),"sources":{r:Weights(MODELS[r]).source for r in ("code31","instruction")},
            "index":{"weight_map":{},"metadata":{"total_size":0,"total_parameters":0}},"shards":{}}


@torch.inference_mode()
def midpoint():
    checked()
    record=header("midpoint")
    left,right=(Weights(MODELS[r]) for r in ("code31","instruction"))
    shared=("model_type","hidden_size","intermediate_size","num_hidden_layers","num_attention_heads",
            "num_key_value_heads","vocab_size","layer_types","rope_parameters","tie_word_embeddings")
    if set(left.mapping)!=set(right.mapping) or any(left.cfg.get(k)!=right.cfg.get(k) for k in shared):
        raise ValueError("Source architecture differs")
    for w in (left,right):
        for name,digest in w.source["weights"].items():
            verify(w.path/name,digest)
    folder=MODELS["midpoint"]
    folder.mkdir(parents=True,exist_ok=True)
    with ExitStack() as ctx:
        a,b=({s:ctx.enter_context(safe_open(w.path/s,framework="pt",device="cpu"))
               for s in w.source["weights"]} for w in (left,right))
        for s,fp in a.items():
            weights={}
            for k in fp.keys():
                x=fp.get_tensor(k).to("cuda:5")
                y=b[right.mapping[k]].get_tensor(k).to("cuda:5")
                weights[k]=((x.float()+y.float())*.5).bfloat16().cpu()
            _serialize(folder,s,weights,record)
    if record["index"]["metadata"]["total_parameters"]!=TOTAL:
        raise ValueError("Midpoint shape changed")
    finalize("midpoint",left,folder,{"results":REPORT},record)
    print("midpoint",sha(receipt("midpoint")),flush=True)


def log_odds(logits):
    frozen=logits[:,list(STOPS)]
    logits=logits.clone()
    logits[:,list(STOPS)]=-torch.inf
    return frozen.logsumexp(-1)-logits.logsumexp(-1)


@torch.inference_mode()
def gather(net,plan,include_if):
    out={}
    with olmo_layer_rope(net):
        for split in ("develop","probe"):
            for domain,seqs in plan[split].items():
                if domain=="if_guard" and not include_if:
                    continue
                h,margin,weight=[],[],[]
                for r in seqs:
                    hidden=net.model(torch.tensor([r["input"]],device=net.device),use_cache=False).last_hidden_state[0,r["positions"]]
                    h.append(hidden)
                    margin.append(log_odds(net.lm_head(hidden).float()))
                    weight.append([3. if pos==r["terminal"] and r["real_finish"]=="eos" else 1. for pos in r["positions"]])
                out[split,domain]={"h":torch.cat(h),"y":torch.cat(margin),"weight":torch.as_tensor(sum(weight,[]),device=net.device)}
    return out


@torch.inference_mode()
def fit():
    plan=checked()
    if FIT.exists():
        raise FileExistsError(FIT)
    teacher=model("code31")
    old=gather(teacher,plan,False)
    del teacher
    torch.cuda.empty_cache()
    net=model("midpoint")
    game=gather(net,plan,True)
    G=solvers.row_basis(game["develop","if_guard"]["h"].float())
    X,Y,W=[],[],[]
    for d in ("math","code"):
        z=game["develop",d]
        X.append(solvers.project(z["h"].float(),G))
        Y.append((old["develop",d]["y"]-z["y"]).clamp(-2,2))
        W.append((z["weight"]/z["weight"].sum()).sqrt())
    coeff=torch.cat(W)
    x=torch.cat(X)*coeff[:,None]
    y=torch.cat(Y)*coeff
    gram=x@x.T
    gram.diagonal().add_(.04*gram.diagonal().mean())
    delta=x.T@torch.linalg.solve(gram,y)
    delta=delta * min(1.,CAP/float(delta.norm()))
    fixed=net.lm_head.weight[list(STOPS)]
    candidate,dose=solvers.actual(fixed,delta,1.)
    rng=torch.Generator().manual_seed(SEED)
    control=torch.randn(delta.shape,generator=rng).to(net.device)
    control=solvers.project(solvers.project(control[None],G),solvers.row_basis(torch.cat(X)))[0]
    control=control*delta.norm()/control.norm()
    other,otherdose=solvers.matched(fixed,control.expand_as(fixed),dose)
    if bool((dose<=0).any()) or float(((dose-otherdose).abs()/dose).max())>.001:
        raise ValueError("The BF16 row-level direction control is not dose matched")
    audit={}
    for role,edits,d in (("midpoint",fixed,torch.zeros_like(dose)),("repair",candidate,dose),("control",other,otherdose)):
        net.lm_head.weight[list(STOPS)]=edits
        rows={}
        for (split,task),state in game.items():
            updated=log_odds(net.lm_head(state["h"]).float())
            target=old[(split,task)]["y"] if task!="if_guard" else state["y"]
            shift=updated-state["y"]
            rows[f"{split}_{task}"]={"n":len(updated),"error_rms":float((updated-target).square().mean().sqrt()),
                    "shift_rms":float(shift.square().mean().sqrt()),"max_change":float(shift.abs().max())}
        audit[role]={"dose_rows":d.tolist(),"stop_hazard":rows}
        if role!="midpoint":
            path=CACHE/f"{role}_rows.pt"
            torch.save(edits.cpu(),path)
            audit[role]["rows_sha256"]=sha(path)
    count={p:{d:sum(len(r["input"]) for r in rows) for d,rows in plan[p].items()} for p in ("develop","probe")}
    report={"plan_sha256":sha(PLAN),"midpoint_sha256":sha(receipt("midpoint")),"control":audit,"capture_input_tokens":count,
            "new_teacher_generation":0,"backward":0,"guard_rank":len(G)}
    write_json(FIT,report)
    print(sha(FIT),audit,flush=True)


def export():
    plan=checked()
    fit=read(FIT)
    verify(PLAN,fit["plan_sha256"])
    verify(receipt("midpoint"),fit["midpoint_sha256"])
    source=Weights(MODELS["midpoint"])
    shards=read(receipt("midpoint"))["shards"]
    for role in ("repair","control"):
        folder=MODELS[role]
        folder.mkdir(parents=True,exist_ok=True)
        path=CACHE/f"{role}_rows.pt"
        verify(path,fit["control"][role]["rows_sha256"])
        edit=torch.load(path,map_location="cpu",weights_only=True)
        record=header(role)|{"fit_sha256":sha(FIT),"midpoint_sha256":fit["midpoint_sha256"],
                            "true_bf16_squared_dose":sum(fit["control"][role]["dose_rows"])}
        for name,digest in shards.items():
            raw=source.path/name
            verify(raw,digest)
            with safe_open(raw,framework="pt",device="cpu") as f:
                data={k:f.get_tensor(k) for k in f.keys()}
                if "lm_head.weight" in data:
                    head=data["lm_head.weight"].clone()
                    head[list(STOPS)]=edit
                    data["lm_head.weight"]=head
                    written,_=_serialize(folder,name,data,record)
                    with safe_open(written,framework="pt",device="cpu") as check:
                        if any(not torch.equal(v.view(torch.int16),check.get_tensor(k).view(torch.int16)) for k,v in data.items()):
                            raise ValueError("Changed a physical midpoint parameter outside the registered edit")
                else:
                    _serialize(folder,name,data,record,shared=(raw,digest))
        if record["index"]["metadata"]["total_parameters"]!=TOTAL:
            raise ValueError("Actual shape changed")
        finalize(role,source,folder,{"results":REPORT},record)
        print(role,sha(receipt(role)),flush=True)


def raw(role):
    return WORK/f"blind_{role}.json"


@torch.inference_mode()
def evaluate(role):
    plan=checked()
    if raw(role).exists():
        raise FileExistsError(raw(role))
    cfg=plan["if_protocol"]
    tok0=Tokenizer.from_file(plan["settings"]["tokenizer"])
    tokenizer=WitnessTokenizer(tok0)
    scorer=instruction.prepare_scorer(cfg["scorer"],cfg["dataset"])
    net=model(role)
    ordered=[(x["row"],x["input"],x["limit"]) for x in plan["blind"]]
    context=((max(len(ids)+limit for _,ids,limit in ordered)+63)//64)*64
    WORK.mkdir(parents=True,exist_ok=True)
    out=[]
    start=time.perf_counter()
    with decoder_layer_rope():
        dec=Decoder(net,batch=16,context=context)
        preflight=dec.verify(ordered[0][1][:40])
        for row,text,n,finish in dec.generate(ordered,list(STOPS),tokenizer,
                    lambda r,t:r["task"]!="ifeval" and early_stop(r,t)):
            ids=list(tokenizer.ids)
            if len(ids)!=n or tok0.decode(ids,skip_special_tokens=False)!=text:
                raise ValueError("Output wrapper lost actual token IDs")
            if row["task"]=="ifeval":
                final,closed=instruction.final_response(text,cfg["tokenizer"]["answer_marker"],True,"<think>")
                details=instruction.score(row["eval"],final,scorer,cfg["generation"]["seed"])|{"closed_think":closed}
            else:
                details=score(row,text)
            out.append({"id":row["id"],"task":row["task"],"text":text,"generated":ids,"finish":finish}|details)
    if len(out)!=len(ordered) or {r["id"] for r in out}!={r["id"] for r,_,_ in ordered} or not all(preflight["top1"]):
        raise ValueError("Incomplete or nonnative evaluation")
    write_json(raw(role),{"plan_sha256":sha(PLAN),"checkpoint_sha256":sha(receipt(role)),
                         "rows":out,"preflight":preflight,"seconds":time.perf_counter()-start})
    print(role,len(out),sha(raw(role)),flush=True)


def summarize():
    plan=checked()
    names=tuple(MODELS)
    data={r:archives.records(raw(r),PLAN,receipt(r),"plan_sha256","checkpoint_sha256") for r in names}
    arr={}
    for t in ("gsm_diag","mbpp_diag","ifeval"):
        ids=[x["row"]["id"] for x in plan["blind"] if x["row"]["task"]==t]
        metric="strict" if t=="ifeval" else "correct"
        arr[t]=np.asarray([[r[i][metric] for i in ids] for r in data.values()],dtype=float)
    point,samples=bootstrap(arr,10_000,SEED)
    point["three_task"],samples["three_task"]=point.pop("specialty"),samples.pop("specialty")
    p2,s2=bootstrap({k:arr[k] for k in ("gsm_diag","mbpp_diag")},10_000,SEED)
    point["primary"],samples["primary"]=p2["specialty"],s2["specialty"]
    i=names.index("repair")
    b=lambda v,x:{"pp":float(v),"ci":np.quantile(x,[.025,.975]).tolist()}
    report={}
    for k,p in point.items():
        q=samples[k]
        report[k]={name:b(p[i]-p[j],q[i]-q[j]) for j,name in enumerate(names) if j!=i}
        report[k]["best_teacher"]=b(p[i]-p[:2].max(),q[i]-q[:2].max(0))
    score_result={"plan_sha256":sha(PLAN),"fit_sha256":sha(FIT),"counts":{k:dict(zip(names,v.sum(1).astype(int).tolist(),strict=True))
                  for k,v in arr.items()},"rates":{k:dict(zip(names,v.tolist(),strict=True)) for k,v in point.items()},"paired":report,
                  "records":{k:sha(raw(k)) for k in names},
                  "admitted":report["primary"]["best_teacher"]["ci"][0]>0 and report["primary"]["midpoint"]["pp"]>0
                    and report["primary"]["control"]["pp"]>0 and point["mbpp_diag"][i]>=point["mbpp_diag"][0]}
    write_json(REPORT/"scores.json",score_result)
    print(score_result,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("freeze","midpoint","fit","export","blind","score"))
    p.add_argument("--role",choices=tuple(MODELS))
    a=p.parse_args()
    if a.action=="freeze":
        freeze()
    elif a.action=="midpoint":
        midpoint()
    elif a.action=="fit":
        fit()
    elif a.action=="export":
        export()
    elif a.action=="score":
        summarize()
    elif a.role:
        evaluate(a.role)
    else:
        p.error("blind needs a role")
