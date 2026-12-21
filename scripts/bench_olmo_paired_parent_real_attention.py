"""Matched real-attention, prior rank-384 and dense native OLMo inference."""

import argparse
import gc
import hashlib
from collections import Counter
from contextlib import ExitStack, nullcontext
from itertools import permutations
from pathlib import Path
from statistics import median
from time import perf_counter

import torch
from safetensors import safe_open
from tokenizers import Tokenizer

import bench_olmo_paired_parent_runtime as prior
from bench_olmo_vocab_tail_embedded_prefill import parity_trace, timing, trace
from bench_olmo_vocab_tail_qk_transfer import relative
from drydistill.compact_olmo3_short_rank import CompactOlmo3ShortRankPairs
from drydistill.compact_projection_prefill import CompactPrefillRows
from drydistill.eval_data import read_jsonl, sha256
from drydistill.eval_run import save
from drydistill.olmo_rope import olmo_layer_rope

ROOT = prior.ROOT/"real_attention_swap"
REPORT = ROOT/"matched_runtime"
LOCK, LAYOUT, OUT = (REPORT/x for x in ("protocol.json","physical_layout.json","result.json"))
CANDIDATE = "rank384_real_attention"
ROLES = ("teacher","rank384",CANDIDATE)
PAIRWISE = (("teacher",CANDIDATE),("rank384",CANDIDATE),("teacher","rank384"))
CONTRASTS = (("teacher",CANDIDATE),("rank384",CANDIDATE),("teacher","rank384"))
METRICS = ("ttft_ms","wall_ms","cuda_ms","ttft_cuda_ms","decode_ms_per_token","decode_cuda_ms_per_token",
           "request_peak_extra_bytes")
PG = Path("data/pg19_long/wiki_pg19_test.jsonl")
NAMESPACE = "drydistill/olmo3-real-attention-native-matched-v1"
STEPS = prior.STEPS


def runtime_descriptions():
    old=prior.read(prior.LOCK)
    new=prior.read(ROOT/"construction.json")
    prior.verify(ROOT/"protocol.json",new["protocol_sha256"])
    metric=prior.read(ROOT/"quality.json")
    prior.verify(ROOT/"construction.json",metric["checkpoint_sha256"])
    if not metric["primary_superiority"] or new["model"]["sha256"]["model.safetensors"]!="f1291ad272c501e0512942d7d0e0b6a49c87a43328d1a04c2c28af7ab10b8b91":
        raise ValueError("Expected precisely the locked quality-qualified real-attention physical checkpoint")
    weight=new["model"]
    result={"teacher":old["teacher"],"rank384":old["student"],CANDIDATE:{
        "path":weight["path"],"params":weight["parameters"],"sha256":weight["sha256"]}}
    for k,m in result.items():
        for name in ("config.json","tokenizer.json"):
            prior.verify(Path(m["path"])/name,m["sha256"][name])
    for name in ("embedding_parent.safetensors","embedding_second_parent.safetensors","tokenizer.json"):
        if result["rank384"]["sha256"][name]!=result[CANDIDATE]["sha256"][name]:
            raise ValueError(f"The same-shape vocabulary changed for {name}")
    return result


def layout(models):
    cfgs={}
    state={}
    for role in ROLES[1:]:
        path=Path(models[role]["path"])
        cfgs[role]=prior.read(path/"config.json")
        with safe_open(path/"model.safetensors",framework="pt",device="cpu") as f:
            state[role]={k:f.get_slice(k).get_shape() for k in f.keys()}
        for name in ("embedding_parent.safetensors","embedding_second_parent.safetensors"):
            prior.verify(path/name,models[role]["sha256"][name])
    a,b=(cfgs[k] for k in ROLES[1:])
    if state["rank384"]!=state[CANDIDATE] or state["rank384"]["model.embed_tokens.basis"]!=[384,4096]:
        raise ValueError("The comparison requires an unchanged physical layout, including rank 384")
    if {k:v for k,v in a.items() if k not in ("compact_query","compact_key")} != {
        k:v for k,v in b.items() if k not in ("compact_query","compact_key")
    }:
        raise ValueError("Native runtime configuration changed outside Q/K physical rows")
    projected=[]
    for dim in ("compact_query","compact_key"):
        for i,(old,new) in enumerate(zip(a[dim],b[dim],strict=True)):
            left,right=set(old["keep"]),set(new["keep"])
            if (Counter(r//128 for r in left)!=Counter(r//128 for r in right)
                or old["rank"]!=new["rank"] or old["rank"]!=9 or not old["diagonal"] or not new["diagonal"]):
                raise ValueError("Runtime widths or per-head geometry changed unexpectedly")
            if old["keep"]!=sorted(left) or new["keep"]!=sorted(right):
                raise ValueError("Expected exact increasing live-row order in both physical weights")
            projected.append({"projection":dim,"layer":i,"kept":len(left),
                              "changed_live_rows":len(left^right),"linear_rms_rank":8,"diagonal_rms":True})
    return {"unchanged_registered_tensor_shapes":len(state["rank384"]),"identical_rank384_token_tables":True,
            "identical_per_head_counts":True,"native_vocab_size":a["vocab_size"],"layers":projected}


def known_runtime_inputs():
    known_ids,prefixes,sources=set(),set(),{}
    archives=sorted(set(prior.ROOT.parent.glob("olmo3*/**/protocol.json"))|
                    set(Path("reports/delta_geometry").glob("math_delta_path_qk_ffn*/protocol.json")))
    hints=("runtime","graph","prefill","decode","short_rank","mask_exact","energy","compact_norm")
    archives=[p for p in archives if REPORT not in p.parents and any(h in str(p.parent) for h in hints)]
    archives.extend((prior.LOCK,prior.common.LOCK))

    def split(blob):
        if isinstance(blob,dict):
            row=blob.get("id",blob.get("doc_id"))
            ids=blob.get("ids")
            if isinstance(row,str):
                known_ids.add(row)
            if isinstance(ids,list) and len(ids)>=64 and all(type(v)==int for v in ids[:64]):
                prefixes.add(tuple(ids[:64]))
            for item in blob.get("documents",[]):
                if isinstance(item,str):
                    known_ids.add(item)
            for item in blob.values():
                if isinstance(item,(dict,list)):
                    split(item)
        elif isinstance(blob,list):
            for item in blob:
                if isinstance(item,(dict,list)):
                    split(item)

    for path in dict.fromkeys(archives):
        blob=prior.read(path)
        if isinstance(blob,dict) and "cases" in blob:
            split(blob["cases"])
            sources[str(path)]=sha256(path)
    return known_ids,prefixes,sources


def freeze():
    if LOCK.exists():
        p=prior.read(LOCK)
        for path,value in p["sources_sha256"].items():
            prior.verify(Path(path),value)
        return p
    models=runtime_descriptions()
    evidence=layout(models)
    old_runs,already,archives=known_runtime_inputs()
    base=prior.read(prior.ROOT/"plan.json")
    selected=set(base["selected_ids"])
    tok=Tokenizer.from_file(str(Path(models[CANDIDATE]["path"])/"tokenizer.json"))
    held=prior.read(ROOT/"protocol.json")["fresh_c4"]["records"]
    cases={}
    for key,length,rows in (("c4",192,held),("pg19",640,read_jsonl(PG))):
        hits=[]
        for row in sorted(rows,key=lambda x:hashlib.sha256(f"{NAMESPACE}/{key}/{x['id']}".encode()).digest()):
            if row["id"] in old_runs:
                continue
            seq=row.get("ids") or tok.encode(row["text"],add_special_tokens=False).ids
            ids=seq[:length+STEPS-1]
            if len(ids)!=length+STEPS-1 or tuple(ids[:64]) in already:
                continue
            prefix=[i for i,t in enumerate(ids[:length]) if t in selected]
            suffix=[i for i,t in enumerate(ids[length:],length) if t in selected]
            if not prefix or not suffix:
                continue
            hits.append({"id":row["id"],"ids":ids,"prefix_tail_positions":prefix,"suffix_tail_positions":suffix})
            already.add(tuple(ids[:64]))
            old_runs.add(row["id"])
            if len(hits)==2:
                break
        if len(hits)!=2:
            raise ValueError(f"Need two genuine independent {key} requests with real compressed input rows")
        cases[key]={"length":length,"requests":hits}
    REPORT.mkdir(parents=True,exist_ok=True)
    prior.seal(LAYOUT,evidence)
    files=(Path(__file__),Path(prior.__file__),prior.LOCK,prior.OUT,ROOT/"protocol.json",ROOT/"construction.json",
           ROOT/"quality.json",ROOT/"original_utility/quality_gate_decisions.json",PG,LAYOUT,
           Path("src/drydistill/olmo_paired_parent_runtime.py"),
           Path("src/drydistill/compact_projection_prefill.py"),Path("src/drydistill/compact_olmo3_short_rank.py"),
           Path("src/drydistill/olmo3_fused_dynamic_rollout.py"),Path("src/drydistill/olmo3_embedded_prefill_graph.py"),
           Path("src/drydistill/olmo3_dynamic_rollout.py"),Path("src/drydistill/olmo_rope.py"),
           Path("scripts/bench_olmo_vocab_tail_embedded_prefill.py"))
    return prior.seal(LOCK,{
        "models":models,"cases":cases,"sources_sha256":archives|{str(p):sha256(p) for p in files},
        "sequence_steps_including_first":STEPS,"metrics":list(METRICS),"bootstrap":{"replicates":10000,"seed":2026122001},
        "full_request_teacher_ci95_upper_limit":5.0,"rounds":12,"warmup_rounds":2,
        "placement":"Same CUDA card. >=43 GiB free load all three concurrently, 34–43 GiB run three contemporaneous "
                    "same-card pairs. Do not compare timings across pairs. Below 34 GiB defer without loading.",
        "b1":"Fixed eager-equivalent original native SDPA prefill graph and whole decode graph per each physical "
             "weight. Students both use the same sparse dual reference and same short-rank Q/K routine. "
             "Strict native fixed, foreign-prefix reentry and free comparisons cover 32 full BF16 logits, IDs, "
             "all 32 layers' occupied prefix and final K/V and lengths. If graph parity fails, verify all-arm "
             "matched eager under the same checks, preserve the negative graph evidence and only then time.",
        "b2":"Whole real B2 requests use native BF16 layerwise SDPA, equal lengths and no padding in every arm. "
             "Students have the exact sparse prefill vocabulary and two-reference single-step routine. "
             "Compact Q/K prefill uses original projection arithmetic with Triton restoration, B2 decode stays "
             "eager with native compact arithmetic. Verify default and explicit all-one mask, fixed/free, all "
             "logits and all occupied prefix/final KV for each model vs itself.",
        "timing":"Every matched arm sees the same ready pinned CPU tokenizer IDs and same actual forced text "
                 "continuation. Synchronize to deliver first ID or first two IDs, then return the complete "
                 "remaining 31 predictions together. No cross-weight logits parity gate. Store actual IDs "
                 "and scope-matched graph/prefill allocations. Six rotating permutations twice for three "
                 "resident weights or two permutations six times for each two-weight residency pair.",
    })


def tensor_inputs(case,batch,device):
    n=case["length"]
    pool=case["requests"]
    cpu=torch.tensor([row["ids"][:n] for row in pool[:batch]],dtype=torch.long,pin_memory=True)
    forced=torch.tensor([row["ids"][n:] for row in pool[:batch]],device=device).T.contiguous().unsqueeze(-1)
    return cpu,forced


class Weight:
    def __init__(self,label,info,device):
        self.label=label
        self.model=(prior.load_checkpoint if label=="teacher" else prior.load_paired_parent_vocab)(Path(info["path"]),device)
        if self.model.dtype!=torch.bfloat16 or sum(v.numel() for v in self.model.parameters())!=info["params"]:
            raise ValueError("Physical runtime model changed")
        self.embedding=self.model.get_input_embeddings()
        self.fast=None if label=="teacher" else prior.FixedPairedParentInput(self.embedding)
        self.prefill=None if label=="teacher" else CompactPrefillRows(self.model)
        self.scope=nullcontext if label=="teacher" else self.prefill.active

    def install(self,enabled):
        self.model.set_input_embeddings(self.fast if enabled and self.fast is not None else self.embedding)


class Eager:
    def __init__(self,weight,cpu):
        self.weight=weight
        self.model=weight.model
        self.sparse=None if weight.fast is None else prior.PairedParentSparsePrefill(weight.embedding,cpu.shape)

    def prefill(self,cpu):
        with self.weight.scope():
            if self.sparse is not None:
                return self.model(inputs_embeds=self.sparse(cpu),use_cache=True,logits_to_keep=1)
            return self.model(input_ids=prior.common.upload(cpu,self.model.device),use_cache=True,logits_to_keep=1)

    def check(self,cpu,suffix,mask):
        gpu=prior.common.upload(cpu,self.model.device)
        self.weight.install(False)
        plain=prior.native_trace(self.model,gpu,suffix,mask=mask)
        self.weight.install(True)
        with self.weight.scope():
            sparse=None if self.sparse is None else lambda:self.sparse(cpu)
            opt=prior.native_trace(self.model,gpu,suffix,sparse,mask)
        return parity_trace(plain,opt)

    def measure(self,cpu,suffix):
        device=self.model.device
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        memory=torch.cuda.memory_allocated(device)
        a,b,c=(torch.cuda.Event(enable_timing=True) for _ in range(3))
        start=perf_counter()
        a.record()
        record=self.prefill(cpu)
        first=prior.without_eos(record.logits,self.model.config.eos_token_id)
        b.record()
        first_ids=first.flatten().tolist()
        ttft=perf_counter()
        cache=record.past_key_values
        more=[]
        for ids in suffix:
            record=self.model(input_ids=ids,past_key_values=cache,use_cache=True,logits_to_keep=1)
            cache=record.past_key_values
            more.append(prior.without_eos(record.logits,self.model.config.eos_token_id))
        all_more=torch.stack(more)
        c.record()
        result=first_ids+all_more.flatten().tolist()
        finish=perf_counter()
        return {"ttft_ms":1000*(ttft-start),"wall_ms":1000*(finish-start),"cuda_ms":a.elapsed_time(c),
                "ttft_cuda_ms":a.elapsed_time(b),"decode_ms_per_token":1000*(finish-ttft)/len(suffix),
                "decode_cuda_ms_per_token":b.elapsed_time(c)/len(suffix),
                "request_peak_extra_bytes":torch.cuda.max_memory_allocated(device)-memory,"ids":result}


class Graph:
    def __init__(self,weight,cpu,seed):
        self.eager=Eager(weight,cpu)
        self.weight=weight
        self.model=weight.model
        self.weight.install(True)
        seed_ids=prior.common.upload(seed,self.model.device)
        sparse=self.eager.sparse
        if weight.fast is None:
            self.decode,dec=prior.touch_graph(prior.CapturedOlmo3DynamicDecode,self.model,seed_ids,STEPS-1)
        else:
            pair=CompactOlmo3ShortRankPairs(self.model)
            self.decode,dec=prior.touch_graph(prior.CapturedOlmo3FusedDynamicDecode,self.model,seed_ids,STEPS-1,pair)
        self.graph,pref=prior.common.time_of(self.model,weight.scope,seed_ids)
        self.cost={"decode":dec,"prefill_setup_ms":pref}

    def prefill(self,cpu):
        if self.eager.sparse is None:
            return self.graph(prior.common.upload(cpu,self.model.device))
        self.graph.hidden.copy_(self.eager.sparse(cpu))
        self.graph.graph.replay()
        return self.graph.output

    def check(self,cpu,suffix):
        gpu=prior.common.upload(cpu,self.model.device)
        self.weight.install(False)
        plain=prior.native_trace(self.model,gpu,suffix)
        self.weight.install(True)
        opt=trace(self.model,self.prefill,self.decode,cpu,suffix)
        return parity_trace(plain,opt)

    def measure(self,cpu,suffix):
        return timing(self.model,self.prefill,self.decode,cpu,suffix)


def proof_ok(q,batch,n):
    return (q["exact"] and q["positions"]==q["exact_positions"]==STEPS and q["same_ids"]
            and q["prefix_exact_layers"]==q["final_exact_layers"]==32
            and len(q["old_ids"])==len(q["new_ids"])==STEPS*batch
            and {x for k,x in q["lengths"].items() if k.startswith("prefix")}=={n}
            and {x for k,x in q["lengths"].items() if k.startswith("final")}=={n+STEPS-1})


def summarize(rounds,roles,plan):
    summary={"medians":{role:{k:median(row[role][k] for row in rounds) for k in METRICS} for role in roles},
             "paired":{}}
    for before,after in CONTRASTS:
        if before in roles and after in roles:
            summary["paired"][f"{after}_vs_{before}"]={
                k:relative(rounds,after,before,k,plan["bootstrap"]) for k in METRICS
            }
    current=summary["paired"].get(f"{CANDIDATE}_vs_teacher")
    if current:
        summary["candidate_teacher_request_upper_pass"]=(current["wall_ms"]["paired_95_percent"][1]<=
                                                           plan["full_request_teacher_ci95_upper_limit"])
    return summary


def time_arms(arms,cpu,suffix,proof,native_fixed,plan):
    roles=tuple(arms)
    orders=tuple(permutations(roles))
    orders=orders*(plan["rounds"]//len(orders))
    rounds=[]
    for i,order in enumerate((orders[-1],orders[-2],*orders)):
        row={"order":list(order)}
        for arm in order:
            expected=proof[arm][native_fixed]["old_ids"]
            row[arm]=arms[arm].measure(cpu,suffix)
            if row[arm]["ids"]!=expected:
                raise ValueError("A timed arm delivered IDs different from the preceding exact native proof")
        if i>=plan["warmup_rounds"]:
            rounds.append(row)
    return {"rounds":rounds,**summarize(rounds,roles,plan)}


def run_case(weights,case,batch,device,plan,update):
    cpu,suffix=tensor_inputs(case,batch,device)
    n=case["length"]
    item={"length":n,"batch":batch,"gpu_before":prior.common.gpu_snapshot(device)}
    if batch==1:
        seed=torch.tensor([case["requests"][1]["ids"][:n]],dtype=torch.long,pin_memory=True)
        arms={a:Graph(weight,cpu,seed) for a,weight in weights.items()}
        item["capture"]={a:g.cost for a,g in arms.items()}
        conditions=(("forced",cpu,suffix),("foreign_forced",seed,suffix),("free_reentered",cpu,None))
        proof = {a:{label:g.check(tokens,force) for label,tokens,force in conditions}
                 for a,g in arms.items()}
        item["graph_proof"]=proof
        item["mode"]="matched_graph"
        item["qualified"]=all(proof_ok(q,batch,n) for row in proof.values() for q in row.values())
        update(item)
        if item["qualified"]:
            item["timing"]=time_arms(arms,cpu,suffix,proof,"forced",plan)
            return item
        del arms
        gc.collect()
        torch.cuda.empty_cache()
    arms={a:Eager(weight,cpu) for a,weight in weights.items()}
    checks=[(f"{label}_{kind}",force,mask) for label,mask in (("default",False),("explicit",True))
            for kind,force in (("forced",suffix),("free",None))]
    proof={a:{label:v.check(cpu,force,mask) for label,force,mask in checks} for a,v in arms.items()}
    item["eager_proof"]=proof
    item["mode"]="matched_eager"
    item["qualified"]=all(proof_ok(q,batch,n) for row in proof.values() for q in row.values())
    update(item)
    if item["qualified"]:
        item["timing"]=time_arms(arms,cpu,suffix,proof,"default_forced",plan)
    return item


@torch.inference_mode()
def run(device):
    if OUT.exists():
        raise FileExistsError(OUT)
    plan=freeze()
    torch.cuda.set_device(device)
    free=torch.cuda.mem_get_info(device)[0]
    if free<34*2**30:
        raise RuntimeError("The frozen protocol requires at least 34 GiB on the same card")
    torch.use_deterministic_algorithms(True)
    for role,model in plan["models"].items():
        path=Path(model["path"])
        for k,h in model["sha256"].items():
            prior.verify(path/k,h)
    groups=(ROLES,) if free>=43*2**30 else PAIRWISE
    result={"protocol_sha256":sha256(LOCK),"start":prior.common.gpu_snapshot(device),
            "free_before_load_bytes":free,"residency":[list(g) for g in groups],"groups":{}}
    for group in groups:
        ident="_".join(group)
        weights={r:Weight(r,plan["models"][r],device) for r in group}
        stored={"storage_bytes":{r:prior.row_storage(w.model) for r,w in weights.items()},"cases":{}}
        result["groups"][ident]=stored
        print("loaded",ident,flush=True)
        with ExitStack() as stack:
            for weight in weights.values():
                stack.enter_context(olmo_layer_rope(weight.model))
            for name,case in plan["cases"].items():
                for batch in (1,2):
                    key=f"{name}_b{batch}"
                    def checkpoints(data):
                        stored["cases"][key]=data
                        save(OUT,result)
                    out=run_case(weights,case,batch,device,plan,checkpoints)
                    out["gpu_after"]=prior.common.gpu_snapshot(device)
                    checkpoints(out)
                    print(key,out["mode"],out["qualified"],out.get("timing",{}).get("paired",{}).get(
                        f"{CANDIDATE}_vs_teacher",{}).get("wall_ms"),flush=True)
                    gc.collect()
                    torch.cuda.empty_cache()
        del weight,weights
        gc.collect()
        torch.cuda.empty_cache()
    result["finish"]=prior.common.gpu_snapshot(device)
    save(OUT,result)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("freeze","run"))
    parser.add_argument("--device",default="cuda:2")
    opt=parser.parse_args()
    if opt.action=="freeze":
        freeze()
        print("frozen",sha256(LOCK),flush=True)
    else:
        run(torch.device(opt.device))
