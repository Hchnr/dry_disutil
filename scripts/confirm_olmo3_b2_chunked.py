"""Frozen wider B2 holdout for exact eight-step OLMo 3 Flash replay."""

import argparse
import gc
import os
from contextlib import nullcontext
from hashlib import sha256
from pathlib import Path
from statistics import median
from time import perf_counter

import torch
from bench_olmo_bpe_native import gpu_snapshot
from tokenizers import Tokenizer

from drydistill.compact_olmo3_b2 import CompactOlmo3B2Pairs, Olmo3B2Decoder
from drydistill.eval_data import read_jsonl
from drydistill.olmo3_b2_buffered import BufferedB2Decode
from drydistill.olmo3_b2_chunked import ChunkedB2Decode
from scripts import bench_fused_qk_ffn_compact_norm as loader
from scripts import bench_fused_qk_ffn_native as base
from scripts import bench_fused_qk_ffn_short_rank as stats
from scripts import confirm_fused_qk_ffn_prefill_rms as b1
from scripts import confirm_fused_qk_ffn_short_rank as older
from scripts import confirm_olmo3_b2_buffered as previous
from scripts import confirm_olmo3_ffn128_b2 as b2
from scripts.confirm_olmo2_decode_norm import fingerprint, old_ids
from scripts.ifeval_run import sha, verify, write_json
from scripts.math_code_readiness import read_json

ROOT = previous.ROOT.parent / "math_delta_path_ffn128_b2_chunked"
LOCK, OUT = ROOT / "protocol.json", ROOT / "result.json"
PREVIOUS_SHA = "376e0957516398a2435a14e40356d31d20a49f19b30a739d0931fec1b6e36140"
NAMESPACE = "drydistill/olmo3-ffn128-eight-step-b2-v1/"
LENGTHS = {"c4":768,"pg19":1088}
CONTEXT, STEPS = 1152, 64
ROLES = ("dense_single","dense_chunk","ffn128_single","ffn128_chunk")
ROTATIONS = [ROLES[i:] + ROLES[:i] for i in range(len(ROLES))]
ORDERS = [order for r in ROTATIONS for order in (r,r[::-1])] * 2


def freeze():
    old, _ = previous.freeze()
    verify(previous.OUT,PREVIOUS_SHA)
    result = read_json(previous.OUT)
    if result["protocol_sha256"] != sha(previous.LOCK) or not result["precision_gate"]:
        raise ValueError("Expected the original unchanged buffered B2 evidence")
    paths=(older.LOCK,b1.LOCK,b2.LOCK,previous.LOCK)
    archived=[read_json(p) for p in paths]
    used=set().union(*(set(old_ids(v)) for v in archived))
    heads=set(archived[0]["excluded_first_256_sha256"]) | set(archived[1]["excluded_first_256_sha256"])
    heads.update(x["first_256_sha256"] for x in archived[1]["independent_cases"].values())
    heads.update(r["first_256_sha256"] for table in archived[2:] for c in table["cases"].values() for r in c["rows"])
    token_paths={r:base.PATHS[r]/"tokenizer.json" for r in ("dense","ffn128")}
    tok={r:Tokenizer.from_file(str(p)) for r,p in token_paths.items()}
    fixed, inputs={},{}
    for name,length in LENGTHS.items():
        corpus=base.CORPUS[name][0]
        end=length+STEPS
        if end>CONTEXT:
            raise ValueError("Candidate shape would exceed the frozen shared cache")
        ordered=sorted(read_jsonl(corpus),key=lambda r:sha256((NAMESPACE+name+"/"+r["id"]).encode()).digest())
        prefixes, tails, records=[],[],[]
        for r in ordered:
            if r["id"] in used:
                continue
            tokens=tok["ffn128"].encode(r["text"],add_special_tokens=False).ids
            head=fingerprint(tokens[:256])
            if len(tokens)<end or head in heads:
                continue
            if tok["dense"].encode(r["text"],add_special_tokens=False).ids[:end]!=tokens[:end]:
                raise ValueError("The two native tokenizers must yield identical actual inputs")
            prefixes.append(tokens[:length])
            tails.append(tokens[length:end])
            records.append({"id":r["id"],"first_256_sha256":head,"prefix_sha256":fingerprint(prefixes[-1]),
                            "suffix_sha256":fingerprint(tails[-1])})
            heads.add(head)
            used.add(r["id"])
            if len(records)==2:
                break
        if len(records)!=2:
            raise ValueError("Need two truly untimed real B2 documents per cohort")
        inputs[name]=(prefixes,tails)
        fixed[name]={"data":str(corpus),"data_sha256":sha(corpus),"tokens_per_row":length,"rows":records}
    sources=[Path(__file__),Path("src/drydistill/olmo3_b2_chunked.py"),previous.OUT,*paths,*token_paths.values()]
    lock=base.seal(LOCK,{
        "source_sha256":{str(p):sha(p) for p in sources}, "checkpoints":old["checkpoints"],
        "selection_namespace":NAMESPACE,"cases":fixed,"batch":2,"context_cache":CONTEXT,
        "decode_steps":STEPS,"chunk_steps":ChunkedB2Decode.block_steps,"roles":list(ROLES),
        "orders":[list(x) for x in ORDERS],
        "precision":"For all original model controls require exact native student B2 logits and true greedy. "
                    "For each new chunk path require exact first and 64 forced full BF16 vocab vectors per row, "
                    "65 including-first actual device greedy IDs per row, and complete occupied post-forced "
                    "K/V byte hashes. Captured prefill also requires whole populated K/V and first logits.",
        "policy":"Use the same fixed prefill CUDA graph and first-token sync for both weights and both tail "
                 "policies. If either prefill capture fails exactness for a cohort, keep eager prefill for all "
                 "its arms. If either chunk graph fails parity, preserve its report and run only the original "
                 "single-step buffered pair on the same independently frozen cohort. Never select by timing.",
        "timing":"Fixed 16 rotated pairs, with one warm round. All arms share the same physical KV storage "
                 "sequentially and overwrite from position zero. Compare both models at identical eight-step "
                 "or identical single-step entry, include first host delivery and an actual bulk copy of 128 "
                 "tail IDs. Archive steady peak and setup/private-pool overhead.",
        "near_dense_upper_percent":5.0,
    })
    return lock,inputs


def trace(decoder, scope, graph, buffer, prompts, tails):
    logits, first = previous.prefill(decoder,scope,graph,prompts)
    logits = logits.clone()
    first_kv = previous.cache_sha(decoder,len(prompts[0]))
    buffer.load_forced(previous.suffix_tensor(tails))
    _, steps = buffer.run(first,forced=True,collect_logits=True)
    fixed = torch.stack([logits,*steps]).cpu()
    full_kv = previous.cache_sha(decoder,len(prompts[0])+STEPS)
    _, first = previous.prefill(decoder,scope,graph,prompts)
    greedy, _ = buffer.run(first,forced=False)
    free = torch.cat((first[None,:],greedy),dim=0).T.tolist()
    return (fixed,free), first_kv, full_kv


def audit(reference, candidate):
    answer = b2.compare(reference[0],candidate[0])
    return {"end_to_end":answer,"reference_prefill_kv":reference[1],"trial_prefill_kv":candidate[1],
            "reference_full_kv":reference[2],"trial_full_kv":candidate[2],
            "exact":answer["exact"] and reference[1:]==candidate[1:]}


def capture_chunks(decoders, scopes, length, device):
    before=(torch.cuda.memory_allocated(device),torch.cuda.memory_reserved(device))
    t0=perf_counter()
    graphs={r:ChunkedB2Decode(d,length,STEPS,scopes[r]) for r,d in decoders.items()}
    torch.cuda.synchronize(device)
    after=(torch.cuda.memory_allocated(device),torch.cuda.memory_reserved(device))
    return graphs,{"capture_ms":1000*(perf_counter()-t0),"allocated_gib":(after[0]-before[0])/2**30,
                   "reserved_gib":(after[1]-before[1])/2**30}


@torch.inference_mode()
def run(device):
    if OUT.exists():
        raise FileExistsError(OUT)
    lock, cases=freeze()
    torch.cuda.set_device(device)
    torch.use_deterministic_algorithms(True)
    if torch.cuda.mem_get_info(device)[0]<30*1024**3:
        raise RuntimeError("Need 30 GiB free for this homogeneous two-model deployment comparison")
    output={"protocol_sha256":sha(LOCK),"gpu_start":gpu_snapshot(device),
            "student_reference":{},"cases":{}}
    student_model=loader.verified_model(lock,"ffn128",device)
    compact=CompactOlmo3B2Pairs(student_model)
    student=Olmo3B2Decoder(student_model,CONTEXT,runtime=compact)
    native_student=Olmo3B2Decoder(student_model,CONTEXT,shared_cache=student.cache)
    for name,(prefix,suffix) in cases.items():
        a=b2.readout(native_student,nullcontext,prefix,suffix)
        b=b2.readout(student,compact.active,prefix,suffix)
        parity=b2.compare(a,b)
        output["student_reference"][name]=parity
        print("prior runtime bitwise",name,parity["exact_vectors"],parity["same_free_id_count"],parity["exact"],flush=True)
        write_json(OUT,output)
    del native_student,a,b
    if not all(record["exact"] for record in output["student_reference"].values()):
        output.update(precision_gate=False,stopped_at="native_student",gpu_final=gpu_snapshot(device))
        write_json(OUT,output)
        return
    gc.collect()
    torch.cuda.empty_cache()
    dense_model=loader.verified_model(lock,"dense",device)
    dense=Olmo3B2Decoder(dense_model,CONTEXT,shared_cache=student.cache)
    models={"dense":dense,"ffn128":student}
    scopes={"dense":nullcontext,"ffn128":compact.active}
    output["shared_kv_bytes"]=sum(t.numel()*t.element_size() for t in student.cache)
    for name,(prompts,tails) in cases.items():
        length=len(prompts[0])
        record={"raw_rounds":[],"orders":[]}
        output["cases"][name]=record
        single={r:BufferedB2Decode(d,length,STEPS) for r,d in models.items()}
        eager={r:trace(d,scopes[r],None,single[r],prompts,tails) for r,d in models.items()}
        prefills={}
        try:
            prefills,record["prefill_setup"]=previous.capture_pair(models,scopes,length,device)
            captured={r:trace(d,scopes[r],prefills[r],single[r],prompts,tails) for r,d in models.items()}
            record["prefill_exact"]={r:audit(eager[r],captured[r]) for r in models}
        except RuntimeError as exc:
            record["prefill_error"]=str(exc)
        if prefills and all(v["exact"] for v in record.get("prefill_exact",{}).values()) and "prefill_exact" in record:
            single_reference=captured
            record["prefill_mode"]="fixed"
        else:
            prefills={}
            single_reference=eager
            record["prefill_mode"]="eager"
            gc.collect()
            torch.cuda.empty_cache()
        chunks={}
        try:
            chunks,record["chunk_setup"]=capture_chunks(models,scopes,length,device)
            record["chunk_exact"]={r:audit(single_reference[r],trace(d,scopes[r],prefills.get(r),chunks[r],
                                                                    prompts,tails)) for r,d in models.items()}
        except RuntimeError as exc:
            record["chunk_error"]=str(exc)
        exact=bool(chunks) and "chunk_exact" in record and all(v["exact"] for v in record["chunk_exact"].values())
        if not exact:
            chunks={}
            gc.collect()
            torch.cuda.empty_cache()
        record["mode"]="eight_step" if exact else "single_step"
        active=ROLES if exact else ("dense_single","ffn128_single")
        record["active_arms"]=list(active)
        record["gpu_before_timing"]=gpu_snapshot(device)
        print("selected",name,record["prefill_mode"],record["mode"],flush=True)
        write_json(OUT,output)
        for i, order in enumerate((ROLES[::-1],*ORDERS)):
            row={}
            observed_order=[r for r in order if r in active]
            for arm in observed_order:
                role="dense" if arm.startswith("dense") else "ffn128"
                buffer=chunks[role] if arm.endswith("chunk") else single[role]
                row[arm]=previous.measure_buffered(models[role],scopes[role],prefills.get(role),buffer,prompts,tails)
            if i:
                record["orders"].append(observed_order)
                record["raw_rounds"].append(row)
                print("replay pair",name,i,{r:round(z["request_ms"],2) for r,z in row.items()},flush=True)
                write_json(OUT,output)
        fields=(*stats.TIMING_FIELDS,"batch_output_per_second")
        record["timing"]=stats.estimate(record["raw_rounds"],fields,active)
        if exact:
            record["dense_policy"]=stats.estimate(record["raw_rounds"],fields,("dense_single","dense_chunk"))
        memory=("peak_allocated_gib","incremental_peak_gib","start_allocated_gib")
        record["memory_median_gib"]={key:{r:median(v[r][key] for v in record["raw_rounds"]) for r in active}
                                     for key in memory}
        compare="dense_chunk" if exact else "dense_single"
        upper=record["timing"]["request_ms"]["paired_vs"][compare]["paired_95_percent"][1]
        record["near_dense"]=upper<=lock["near_dense_upper_percent"]
        record["gpu_after_timing"]=gpu_snapshot(device)
        write_json(OUT,output)
        del chunks,prefills,single,buffer,eager,single_reference
        if "captured" in locals():
            del captured
        gc.collect()
        torch.cuda.empty_cache()
    output["native_gate"]=True
    output["chunk_exact_both"]=all(x["mode"]=="eight_step" for x in output["cases"].values())
    output["near_dense_both"]=all(x["near_dense"] for x in output["cases"].values())
    output["gpu_final"]=gpu_snapshot(device)
    write_json(OUT,output)
    print("complete",sha(OUT),flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage",choices=("freeze","run"))
    ap.add_argument("--device",default="cuda:3")
    arg=ap.parse_args()
    torch.set_num_threads(4)
    if arg.stage=="freeze":
        p,_=freeze()
        print(sha(LOCK),p["cases"])
    elif os.environ.get("CUBLAS_WORKSPACE_CONFIG")==":4096:8":
        run(torch.device(arg.device))
    else:
        raise ValueError("Expected the established deterministic workspace")
