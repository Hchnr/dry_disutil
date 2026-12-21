"""Benchmark the unchanged native Flash Decoder at three fixed fusion allocations."""

import argparse
import gc
import hashlib
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from bench_olmo_bpe_native import gpu_snapshot
from compression_nll import load_checkpoint
from confirm_olmo2_decode_norm import OLD_PLANS, fingerprint, old_ids
from tokenizers import Tokenizer

from drydistill.eval_data import read_jsonl
from drydistill.olmo_decode import Decoder, decoder_layer_rope
from scripts import rebalance_fused_qk_ffn as allocation
from scripts.ifeval_run import REPORTS, sha, verify, write_json
from scripts.math_code_readiness import read_json

FOLDER = REPORTS / "math_delta_path_qk_ffn_native_runtime"
LOCK = FOLDER / "protocol.json"
OUT = FOLDER / "result.json"
ALLOCATION = allocation.LOCK
PRIOR = allocation.REPORT/"ffn128.json"
DIRECT = allocation.energy.previous.FOLDER/"deployment.json"
DENSE = allocation.energy.DENSE
PATHS = {"dense":DENSE,"qk_only":allocation.energy.SOURCE,"ffn128":allocation.ART/"ffn128"}
RECEIPTS = {"dense":DENSE/"fusion.json","qk_only":DIRECT,"ffn128":PRIOR}
PARAMETERS = {"dense":7_298_011_136,"qk_only":6_932_262_912,"ffn128":6_932_262_912}
ROLES = tuple(PATHS)
CORPUS = {"c4":(Path("data/query_c4_host_holdout/wiki_c4_confirmation.jsonl"),384),
          "pg19":(Path("data/pg19_long/wiki_pg19_validation.jsonl"),768)}
TIMING_PLANS = (*OLD_PLANS,
    Path("reports/query_compact/olmo2_decode_norm_independent/protocol.json"),
    Path("reports/query_compact/olmo2_decode_norm_b2/protocol.json"))
NAMESPACE = "drydistill/olmo3-math-code-native-allocation-speed/v1/"
STEPS, ROUNDS, WARM_STEPS = 64, 9, 4


def seal(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():
        if read_json(path)!=obj:
            raise ValueError(f"Frozen receipt changed at {path}")
    else:
        write_json(path,obj)
    return obj


def freeze():
    native = read_json(ALLOCATION)
    settings = native["generation"]
    tok = Tokenizer.from_file(settings["tokenizer"])
    metadata = {}
    for role, path in PATHS.items():
        receipt = read_json(RECEIPTS[role])
        if role=="dense":
            number = receipt["total_parameters"]
            shards = receipt["shards"]
        elif role=="qk_only":
            number = receipt["parameters"]
            shards = {"model.safetensors":receipt["model_sha256"]}
        else:
            verify(ALLOCATION,receipt["protocol_sha256"])
            number = receipt["parameters"]
            shards = {"model.safetensors":receipt["weight_sha256"]}
            verify(path/"config.json",receipt["config_sha256"])
        if number!=PARAMETERS[role]:
            raise ValueError(f"Wrong published parameter count for {role}")
        metadata[role]={"path":str(path),"params":number,"receipt_sha256":sha(RECEIPTS[role]),
                        "shards":shards,"config_sha256":sha(path/"config.json")}
    old_docs = set().union(*(set(old_ids(read_json(p))) for p in TIMING_PLANS))
    hands, entries = {}, {}
    for name,(path,length) in CORPUS.items():
        rows = list(read_jsonl(path))
        old_starts = {fingerprint(tok.encode(x["text"],add_special_tokens=False).ids[:256]) for x in rows if x["id"] in old_docs}
        rows.sort(key=lambda row:hashlib.sha256((NAMESPACE+name+"/"+row["id"]).encode()).digest())
        for row in rows:
            if row["id"] in old_docs:
                continue
            text = row["text"]
            combined = tok.encode(text,add_special_tokens=False).ids
            if len(combined)<length+STEPS or fingerprint(combined[:256]) in old_starts:
                continue
            prefix,suffix = combined[:length],combined[length:length+STEPS]
            for role,model_path in PATHS.items():
                native_ids = Tokenizer.from_file(str(model_path/"tokenizer.json")).encode(text,add_special_tokens=False).ids
                if native_ids[:length+STEPS]!=prefix+suffix:
                    raise ValueError(f"The real-prefix IDs differ for {role}")
            if length+STEPS>settings["cache_length"]:
                raise ValueError("The frozen request exceeds the original Flash cache")
            hands[name]=(prefix,suffix)
            entries[name]={"id":row["id"],"prompt_tokens":length,"dataset":str(path),"data_sha256":sha(path),
                           "token_fingerprint":fingerprint(prefix),"next64_fingerprint":fingerprint(suffix)}
            break
        if name not in hands:
            raise ValueError(f"No unused prefix was long enough in {name}")
    source=[Path(__file__),ALLOCATION,PRIOR,DIRECT,Path("scripts/compression_nll.py"),
            Path("src/drydistill/width_search.py"),Path("src/drydistill/query_compact.py"),
            Path("src/drydistill/olmo_decode.py"),Path("src/drydistill/olmo_rope.py"),Path(settings["tokenizer"])]
    protocol = seal(LOCK,{
        "source_sha256":{str(p):sha(p) for p in source},"roles":metadata,"prefixes":entries,
        "excluded_runtime_protocols":{str(p):sha(p) for p in TIMING_PLANS},
        "excluded_prior_document_ids":sorted(old_docs),"batch":1,"cache":settings["cache_length"],"decode_steps":STEPS,
        "repeat_rounds":ROUNDS,"warmup_steps":WARM_STEPS,"rope":"Original layered Olmo3 decoder",
        "runtime":"Default structure/Flash, prior Decoder.prefill and Step, no extra restoration/fusion or runtime replacement.",
        "residency":"All CPU checkpoints use the same default loader and BF16. Rotate GPU one arm at a time due memory. "
                    "Each residency uses the same fresh capture, warmup and timing. Transfers, model load and capture are outside request timing.",
        "prefix_selection":NAMESPACE,"phase":"Use event and wall time for first-token argmax, 64 corpus continuation steps with standard host synchronization, and complete requests.",
        "behavior":"Distinguish weight divergence from loader math. Finite same-model raw scores only. "
                   "Different weights may produce different logits or free generations; disagreement never rejects a timing arm.",
    })
    return protocol,hands


def host_models(protocol):
    models={}
    for role,path in PATHS.items():
        source=protocol["roles"][role]
        verify(RECEIPTS[role],source["receipt_sha256"])
        verify(path/"config.json",source["config_sha256"])
        for file,digest in source["shards"].items():
            verify(path/file,digest)
        net=load_checkpoint(path,"cpu")
        if sum(p.numel() for p in net.parameters())!=source["params"] or net.dtype!=torch.bfloat16:
            raise ValueError("The normal path did not load the frozen physical BF16 model")
        models[role]=net
        print("verified CPU model",role,source["params"],flush=True)
    return models


def greedy(decoder, prefix):
    token = decoder.prefill([prefix],[0]).argmax(-1).tolist()
    ids = [token[0]]
    for i in range(STEPS-1):
        token = decoder.step(token,[len(prefix)+i])
        ids.append(token[0])
    return ids


def audit(decoder,prefix,suffix):
    follow = torch.tensor(suffix,device=decoder.device)
    scores=[decoder.prefill([prefix],[0]).float().cpu()]
    for i in range(len(suffix)):
        pos=torch.tensor([len(prefix)+i],device=decoder.device,dtype=torch.int32)
        scores.append(decoder.forward(follow[i].reshape(1,1),decoder.slots,pos).float().cpu())
    vectors = torch.cat(scores)
    if not bool(torch.isfinite(vectors).all()):
        raise ValueError("Non-finite same-model forced raw logit outputs")
    return vectors,greedy(decoder,prefix)


def measure(decoder,prefix,suffix):
    device=decoder.device
    torch.cuda.synchronize(device)
    before=torch.cuda.memory_allocated(device)
    torch.cuda.reset_peak_memory_stats(device)
    ev0,ev1,ev2=[torch.cuda.Event(enable_timing=True) for _ in range(3)]
    start=perf_counter()
    ev0.record()
    first=decoder.prefill([prefix],[0]).argmax(-1)
    ev1.record()
    first_id=int(first.item())
    end_first=perf_counter()
    last_id=None
    for i,known in enumerate(suffix):
        last_id=decoder.step([known],[len(prefix)+i])[0]
    ev2.record()
    ev2.synchronize()
    end=perf_counter()
    return {"first_token_ms":(end_first-start)*1000,"first_token_cuda_ms":ev0.elapsed_time(ev1),
            "decode_wall_ms_per_step":(end-end_first)*1000/STEPS,
            "decode_cuda_ms_per_step":ev1.elapsed_time(ev2)/STEPS,
            "request_ms":(end-start)*1000,"request_cuda_ms":ev0.elapsed_time(ev2),
            "first_id":first_id,"last_id_on_forced_path":last_id,
            "allocated_at_start_bytes":before,"peak_allocated_bytes":torch.cuda.max_memory_allocated(device),
            "peak_reserved_bytes":torch.cuda.max_memory_reserved(device)}


def summarize(trials):
    rng=np.random.default_rng(20261219)
    indices=rng.integers(len(trials),size=(10_000,len(trials)))
    out={}
    for key in ("first_token_ms","first_token_cuda_ms","decode_wall_ms_per_step","decode_cuda_ms_per_step","request_ms","request_cuda_ms"):
        matrix={role:np.array([a[role][key] for a in trials]) for role in ROLES}
        points={role:float(np.median(x)) for role,x in matrix.items()}
        comparisons={}
        for role,base in (("qk_only","dense"),("ffn128","dense"),("ffn128","qk_only")):
            samples=100*(np.median(matrix[role][indices],axis=1)/np.median(matrix[base][indices],axis=1)-1)
            comparisons[f"{role}_vs_{base}"]={"change_percent":100*(points[role]/points[base]-1),
                                              "paired_95_percent":np.quantile(samples,[.025,.975]).tolist()}
        out[key]={"median_ms":points,"contrasts":comparisons}
    out["peak_allocated_bytes"]={role:int(np.median([x[role]["peak_allocated_bytes"] for x in trials])) for role in ROLES}
    out["peak_reserved_bytes"]={role:int(np.median([x[role]["peak_reserved_bytes"] for x in trials])) for role in ROLES}
    return out


def behavior(states):
    ref,ids0=states["dense"]
    comparisons={}
    for role in ("qk_only","ffn128"):
        values,ids=states[role]
        delta=values-ref
        distance=delta.norm(dim=-1)/ref.norm(dim=-1).clamp_min(1e-20)
        changed=[i+1 for i,(a,b) in enumerate(zip(ids0,ids,strict=True)) if a!=b]
        comparisons[role]={"forced_top1_matches":int((values.argmax(-1)==ref.argmax(-1)).sum()),
                           "forced_positions":len(values),"forced_relative_l2":distance.tolist(),
                           "median_relative_l2":float(distance.median()),"max_relative_l2":float(distance.max()),
                           "max_absolute_logit":float(delta.abs().max()),"free_changed_positions":changed}
    return {"free_ids":{r:v[1] for r,v in states.items()},"relative_to_dense":comparisons}


@torch.inference_mode()
def run(device):
    from bench_olmo_bpe_native import gpu_snapshot

    lock,data=freeze()
    if OUT.exists():
        raise FileExistsError(OUT)
    torch.cuda.set_device(device)
    torch.use_deterministic_algorithms(True)
    models=host_models(lock)
    output={"protocol_sha256":sha(LOCK),"gpu_initial":gpu_snapshot(device),"cases":{},
            "round_orders":[],"residencies":[]}
    rows={n:[] for n in data}
    traces={n:{} for n in data}
    for rep in range(ROUNDS):
        rotate=rep%len(ROLES)
        order=ROLES[rotate:]+ROLES[:rotate]
        values={n:{} for n in data}
        output["round_orders"].append(list(order))
        for j,role in enumerate(order):
            model=models[role]
            torch.cuda.empty_cache()
            free,_=torch.cuda.mem_get_info(device)
            if free<16*1024**3:
                raise RuntimeError("The shared GPU no longer has enough room for one 7B decoder")
            before=torch.cuda.memory_allocated(device)
            cp_start=perf_counter()
            model.to(device)
            torch.cuda.synchronize(device)
            model_mem=torch.cuda.memory_allocated(device)
            setup=perf_counter()
            with decoder_layer_rope():
                decoder=Decoder(model,batch=1,context=lock["cache"])
            torch.cuda.synchronize(device)
            allocation={"round":rep,"role":role,"free_before_gpu_bytes":free,"model_transfer_s":setup-cp_start,
                        "capture_s":perf_counter()-setup,"model_allocated_bytes":model_mem-before,
                        "decoder_extra_allocated_bytes":torch.cuda.memory_allocated(device)-model_mem,
                        "explicit_kv_bytes":sum(c.numel()*c.element_size() for c in decoder.cache)}
            output["residencies"].append(allocation)
            warm_prompt,warm_suffix=data["c4"]
            decoder.prefill([warm_prompt],[0]).argmax(-1).item()
            for i in range(WARM_STEPS):
                decoder.step([warm_suffix[i]],[len(warm_prompt)+i])
            cases=list(data)
            if (rep+j)%2:
                cases.reverse()
            for name in cases:
                values[name][role]=measure(decoder,*data[name])
            if rep==0:
                for name in data:
                    traces[name][role]=audit(decoder,*data[name])
            del decoder
            gc.collect()
            model.to("cpu")
            torch.cuda.synchronize(device)
            torch.cuda.empty_cache()
        for name in data:
            rows[name].append(values[name])
            output["cases"][name]={"raw_rounds":rows[name],"summary":summarize(rows[name]),"behavior":behavior(traces[name])}
        write_json(OUT,output)
        print("round",rep+1, {n:{r:round(x["request_ms"],2) for r,x in v.items()} for n,v in values.items()},flush=True)
    output["gpu_final"]=gpu_snapshot(device)
    write_json(OUT,output)
    print("complete",sha(OUT),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=("freeze","run"))
    cli.add_argument("--device",default="cuda:3")
    args=cli.parse_args()
    torch.set_num_threads(4)
    if args.stage=="freeze":
        protocol,_=freeze()
        print(sha(LOCK),protocol["prefixes"])
    elif os.environ.get("CUBLAS_WORKSPACE_CONFIG")==":4096:8":
        run(torch.device(args.device))
    else:
        raise ValueError("Use the same deterministic CUDA workspace for all three arms")
