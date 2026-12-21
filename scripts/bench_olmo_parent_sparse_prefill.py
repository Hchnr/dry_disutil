"""Measure exact CPU-indexed parent embeddings in matched native OLMo double graphs."""

import argparse
import gc
from contextlib import ExitStack, nullcontext
from hashlib import sha256 as digest
from itertools import permutations
from pathlib import Path
from statistics import median
from time import perf_counter

import torch
from bench_olmo_bpe_native import gpu_snapshot
from bench_olmo_vocab_tail_dynamic_rollout import PG
from bench_olmo_vocab_tail_embedded_prefill import parity_trace, timing, trace
from bench_olmo_vocab_tail_fused_decode import touch_graph
from bench_olmo_vocab_tail_qk_transfer import METRICS, relative
from compression_nll import load_checkpoint
from eval_olmo_vocab_tail_parent import ROOT as PARENT
from eval_olmo_vocab_tail_sides import read, seal, verify
from tokenizers import Tokenizer

from drydistill.compact_olmo3_short_rank import CompactOlmo3ShortRankPairs
from drydistill.compact_projection_runtime import CompactProjectionRuntime
from drydistill.eval_data import read_jsonl, sha256
from drydistill.eval_run import save
from drydistill.olmo3_dynamic_rollout import CapturedOlmo3DynamicDecode
from drydistill.olmo3_embedded_prefill_graph import CapturedOlmo3EmbeddedPrefill
from drydistill.olmo3_fused_dynamic_rollout import CapturedOlmo3FusedDynamicDecode
from drydistill.olmo_parent_sparse_prefill import ParentSparsePrefill
from drydistill.olmo_rope import olmo_layer_rope
from drydistill.olmo_vocab_parent import load_parent_vocab
from drydistill.olmo_vocab_parent_runtime import SingleTokenParentResidualInput

ROOT=PARENT.with_name("olmo3_parent_sparse_prefill")
LOCK,OUT=ROOT/"protocol.json",ROOT/"result.json"
PREVIOUS=PARENT/"matched_prefill"
PROOF="88c876aafba8c4a8958bae5ee7a3c233c9d51b76b54c7066161832c5f13ff6d4"
RESULT="ecd413ec37572829dfa366a4f0072ca49d1f22d1ce8130d58cf4ece91735a83e"
ARMS=("teacher","parent_native","parent_sparse")
ORDERS=tuple(permutations(ARMS))*2
NAMESPACE="drydistill/olmo3-parent-sparse-embedding-v1/"


def freeze():
    verify(PREVIOUS/"protocol.json",PROOF)
    verify(PREVIOUS/"result.json",RESULT)
    old=read(PREVIOUS/"protocol.json")
    evidence=read(PREVIOUS/"result.json")
    if evidence["protocol_sha256"]!=PROOF or not all(c["qualified"] for c in evidence["cases"].values()):
        raise ValueError("Expected the previous accepted dual graph comparisons")
    history=(PREVIOUS/"protocol.json",PARENT/"matched_graph/protocol.json",
             PARENT.with_name("olmo3_vocab_tail_fused_decode")/"protocol.json",
             PARENT.with_name("olmo3_vocab_tail_embedded_prefill")/"protocol.json",
             PARENT.with_name("olmo3_vocab_tail_mask_exact_rollout")/"protocol.json")
    excluded=set()
    for p in history:
        for case in read(p)["cases"].values():
            excluded.update(tuple(case[z]["ids"][:128]) for z in ("seed","measured"))
    pool=read(PARENT/"plan.json")
    tails=set(pool["selected_ids"])
    tokenizer_path=Path(old["student"]["path"])/"tokenizer.json"
    verify(tokenizer_path,old["student"]["sha256"]["tokenizer.json"])
    tok=Tokenizer.from_file(str(tokenizer_path))
    cases={}
    steps=old["steps_including_first"]-1
    for cohort,length,rows in (("c4",128,pool["fresh"]["records"]),("pg19",384,list(read_jsonl(PG)))):
        accepted=[]
        # For both the smaller and doubled lengths, the microbench uses real B1 and B2 prompts.
        for row in sorted(rows,key=lambda r:digest(f"{NAMESPACE}{cohort}/{r['id']}".encode()).digest()):
            ids=row.get("ids")
            if ids is None:
                ids=tok.encode(row["text"],add_special_tokens=False).ids
            if (len(ids)<2*length or tuple(ids[:128]) in excluded or
                    not any(k in tails for k in ids[:length])):
                continue
            accepted.append({"id":row["id"],"ids":ids[:2*length],
                             "tail_counts":{str(n):sum(k in tails for k in ids[:n]) for n in (length,2*length)}})
            excluded.add(tuple(ids[:128]))
            if len(accepted)==2:
                break
        if len(accepted)!=2:
            raise ValueError("Need two independent real prompts with actual parent-tail rows for each cohort")
        cases[cohort]={"length":length,"micro_lengths":[length,2*length],"sample":accepted[0],"seed":accepted[1],
                       "suffix":accepted[0]["ids"][length:length+steps]}
    files=[Path(__file__),PREVIOUS/"result.json",*history,PG,PARENT/"plan.json",PARENT/"parent.json",
           Path("src/drydistill/olmo_parent_sparse_prefill.py"),Path("src/drydistill/olmo_vocab_parent.py"),
           Path("src/drydistill/olmo3_embedded_prefill_graph.py"),Path("scripts/bench_olmo_vocab_tail_embedded_prefill.py")]
    ROOT.mkdir(parents=True,exist_ok=True)
    return seal(LOCK,{
        **{k:old[k] for k in ("teacher","student","steps_including_first","bootstrap")},
        "source_sha256":{str(p):sha256(p) for p in files},
        "selection_namespace":NAMESPACE,"cases":cases,"orders":[list(o) for o in ORDERS],
        "precision":"Bitwise native versus sparse parent B1/B2 embeddings, plus full-vocabulary BF16, "
                    "actual forced/free IDs, all occupied prefix and final KV in matched B1 full requests. "
                    "Parent ordinary and sparse arms use the same native causal prefill and decode graphs.",
        "timing":"Start every arm with same ready CPU tokenizer IDs. Ordinary routes upload their CUDA IDs; "
                 "sparse route derives and uploads metadata during request timing and retains exact m-row "
                 "BF16 residual GEMM. Microbenchmark uses 12x16 calls per shape and both B1 and B2; "
                 "paired first-token and full B1 request use 12 rounds each.",
    })


def input_ids(rows,n):
    return torch.tensor([x["ids"][:n] for x in rows],dtype=torch.long,pin_memory=True)


def equal(x,y):
    if x.dtype!=torch.bfloat16 or y.dtype!=torch.bfloat16 or x.shape!=y.shape:
        return False
    return x.view(torch.int16).equal(y.view(torch.int16))


def upload(ids,device):
    return ids.to(device,non_blocking=True)


def microbench(teacher, parent, case, device, plan):
    outputs={}
    for n in case["micro_lengths"]:
        for batch in (1,2):
            tokens=input_ids((case["sample"],case["seed"])[:batch],n)
            sparse=ParentSparsePrefill(parent,tokens.shape)
            fn={"teacher":lambda:teacher(upload(tokens,device)),
                "parent_native":lambda:parent(upload(tokens,device)),
                "parent_sparse":lambda:sparse(tokens)}
            base=fn["parent_native"]()
            candidate=fn["parent_sparse"]()
            row={"exact":bool(equal(base,candidate)),"rows":[],"batch":batch,"length":n,
                 "tail_count":sum(x["tail_counts"][str(n)] for x in (case["sample"],case["seed"])[:batch])}
            outputs[f"b{batch}_{n}"]=row
            if not row["exact"]:
                row["max_abs"]=float((base.float()-candidate.float()).abs().max())
                continue
            for r in ARMS:
                fn[r]()
            for order in ORDERS:
                samples={}
                for r in order:
                    torch.cuda.synchronize(device)
                    a,b=(torch.cuda.Event(enable_timing=True) for _ in range(2))
                    t0=perf_counter()
                    a.record()
                    for _ in range(16):
                        fn[r]()
                    b.record()
                    b.synchronize()
                    samples[r]={"wall_us":(perf_counter()-t0)*1e6/16,"cuda_us":a.elapsed_time(b)*1000/16}
                row["rows"].append(samples)
            row["stats"]=summarize(row["rows"],("wall_us","cuda_us"),plan["bootstrap"])
    return outputs


def summarize(rows, metrics, bootstrap):
    return {"median":{r:{k:median(t[r][k] for t in rows) for k in metrics} for r in ARMS},
            "contrasts":{f"{b}_vs_{a}":{k:relative(rows,b,a,k,bootstrap) for k in metrics} for b,a in (
                ("parent_native","teacher"),("parent_sparse","parent_native"),("parent_sparse","teacher"))}}


def time_of(model, scope, seed):
    torch.cuda.synchronize(model.device)
    begin=perf_counter()
    graph=CapturedOlmo3EmbeddedPrefill(model,seed,scope)
    torch.cuda.synchronize(model.device)
    return graph,(perf_counter()-begin)*1000


@torch.inference_mode()
def run(device):
    if OUT.exists():
        raise FileExistsError(OUT)
    plan=freeze()
    torch.cuda.set_device(device)
    torch.use_deterministic_algorithms(True)
    rec={"protocol_sha256":sha256(LOCK),"gpu_start":gpu_snapshot(device),"cases":{}}
    for role in ("teacher","student"):
        for name,expected in plan[role]["sha256"].items():
            verify(Path(plan[role]["path"])/name,expected)
    if torch.cuda.mem_get_info(device)[0] < 34*2**30:
        raise RuntimeError("Need matching teacher and student graph pools on one GPU")
    parent=load_parent_vocab(Path(plan["student"]["path"]),device)
    original=parent.get_input_embeddings()
    parent.set_input_embeddings(SingleTokenParentResidualInput(original))
    compact=CompactProjectionRuntime(parent)
    short=CompactOlmo3ShortRankPairs(parent)
    teacher=load_checkpoint(Path(plan["teacher"]["path"]),device)
    for role,m in (("teacher",teacher),("student",parent)):
        if m.dtype!=torch.bfloat16 or sum(v.numel() for v in m.parameters())!=plan[role]["params"]:
            raise ValueError("Unexpected native physical BF16 model")
    print("verified parent/teacher",flush=True)
    with olmo_layer_rope(teacher),olmo_layer_rope(parent):
        for cohort,case in plan["cases"].items():
            n=case["length"]
            prefix=input_ids((case["sample"],),n)
            seed=input_ids((case["seed"],),n)
            suffix=torch.tensor(case["suffix"],device=device).reshape(-1,1,1)
            seed_device=upload(seed,device)
            row={"length":n,"id":case["sample"]["id"],"seed_id":case["seed"]["id"],
                 "gpu_before":gpu_snapshot(device),"micro":microbench(teacher.get_input_embeddings(),original,case,device,plan)}
            rec["cases"][cohort]=row
            save(OUT,rec)
            print("micro",cohort,{k:(x["exact"],x["tail_count"],x.get("stats",{}).get("median")) for k,x in row["micro"].items()},flush=True)
            td,dcost=touch_graph(CapturedOlmo3DynamicDecode,teacher,seed_device,len(suffix))
            sd,scost=touch_graph(CapturedOlmo3FusedDynamicDecode,parent,seed_device,len(suffix),short)
            gt,tcost=time_of(teacher,nullcontext,seed_device)
            gs,pcost=time_of(parent,compact.active,seed_device)
            sparse=ParentSparsePrefill(original,prefix.shape)
            row["capture"]={"teacher_prefill_ms":tcost,"parent_prefill_ms":pcost,"teacher_decode":dcost,"parent_decode":scost}

            def decode_sparse(tokens):
                gs.hidden.copy_(sparse(tokens))
                gs.graph.replay()
                return gs.output

            def teacher_eager(tokens):
                return teacher(input_ids=upload(tokens,device),use_cache=True,logits_to_keep=1)

            fn={"teacher":lambda ids:gt(upload(ids,device)),
                "parent_native":lambda ids:gs(upload(ids,device)),"parent_sparse":decode_sparse}
            models={"teacher":teacher,"parent_native":parent,"parent_sparse":parent}
            decoders={"teacher":td,"parent_native":sd,"parent_sparse":sd}
            proof={}
            for name,tokens,forced in (("forced",prefix,suffix),("foreign",seed,suffix),("free_after_foreign",prefix,None)):
                proof[name]={
                    "teacher":parity_trace(trace(teacher,teacher_eager,td,tokens,forced),
                                           trace(teacher,fn["teacher"],td,tokens,forced)),
                    "parent":parity_trace(trace(parent,fn["parent_native"],sd,tokens,forced),
                                          trace(parent,fn["parent_sparse"],sd,tokens,forced)),
                }
            row["proof"]=proof
            row["qualified"]=all(p["exact"] for mode in proof.values() for p in mode.values())
            save(OUT,rec)
            print("gate",cohort,row["qualified"],{k:{role:t["exact_positions"] for role,t in mode.items()} for k,mode in proof.items()},flush=True)
            if row["qualified"]:
                for stage,force in (("first",None),("request",suffix)):
                    records=[]
                    for repeat,order in enumerate((ORDERS[-1],ORDERS[-2],*ORDERS)):
                        sample={"order":list(order)}
                        for r in order:
                            sample[r]=timing(models[r],fn[r],decoders[r],prefix,force)
                        field="ids" if force is not None else "first_id"
                        if sample["parent_native"][field]!=sample["parent_sparse"][field]:
                            raise ValueError("Graph timing did not deliver the same parent's token prediction")
                        if repeat>=2:
                            records.append(sample)
                    fields=METRICS if force is not None else ("ttft_ms","ttft_cuda_ms")
                    row[stage]={"rows":records,**summarize(records,fields,plan["bootstrap"])}
                    print("timing",cohort,stage,row[stage]["contrasts"]["parent_sparse_vs_parent_native"][fields[0]],flush=True)
                    save(OUT,rec)
            row["gpu_after"]=gpu_snapshot(device)
            save(OUT,rec)
            del gt,gs,td,sd,fn,decoders,sparse
            gc.collect()
            torch.cuda.empty_cache()
    rec["gpu_final"]=gpu_snapshot(device)
    save(OUT,rec)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action",choices=("freeze","run"))
    cli.add_argument("--device",default="cuda:2")
    args=cli.parse_args()
    if args.action=="freeze":
        freeze()
    else:
        run(torch.device(args.device))
