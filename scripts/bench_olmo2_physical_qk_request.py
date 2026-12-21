"""Conditionally run same-prefix native and compact 64-step request controls."""
import argparse
import gc
import json
from contextlib import nullcontext
from hashlib import sha256 as digest
from pathlib import Path

import numpy as np
import torch
from bench_olmo2_physical_qk_alignment import ARMS, CORPUS, FREEZE, LENGTH, PATHS, RESULT
from bench_olmo2_qk_pair_graph import DECODE, WORKSPACE, measured_request
from bench_olmo_bpe_native import gpu_snapshot
from olmo2_physical_qk_alignment import CONTROL, REPORT, read, seal, verify
from olmo2_plane_validation import load_checkpoint
from tokenizers import Tokenizer

from drydistill.compact_pair_prefill import CompactPairPrefill
from drydistill.eval_data import read_jsonl, sha256
from drydistill.eval_run import save

PLAN = REPORT / "request_protocol.json"
OUTPUT = REPORT / "request.json"
ROUNDS = 5
MIN_GPU_GEMM_IMPROVEMENT_PERCENT = 5


def freeze():
    base = read(FREEZE)
    tok = Tokenizer.from_file(str(CONTROL / "tokenizer.json"))
    cases = {}
    for name,path in CORPUS.items():
        fixed = base["fixed_real_prefixes"][name]
        verify(path,fixed["corpus_sha256"])
        row = next(r for r in read_jsonl(path) if r["id"]==fixed["id"])
        words = tok.encode(row["text"],add_special_tokens=False).ids
        prefix = words[:LENGTH[name]]
        suffix = words[LENGTH[name]:LENGTH[name]+DECODE]
        if digest(json.dumps(prefix).encode()).hexdigest()!=fixed["prompt_sha256"] or len(suffix)!=DECODE:
            raise ValueError("The request must reuse the exact prior prefix and next native corpus tokens")
        cases[name]=(prefix,suffix)
    sources = ["src/drydistill/compact_pair_prefill.py","src/drydistill/compact_projection_prefill.py",
               "src/drydistill/compact_projection_pair_graph.py","scripts/bench_olmo2_qk_pair_graph.py",
               "scripts/olmo2_plane_validation.py", str(Path(__file__).resolve().relative_to(Path.cwd()))]
    fixed = seal(PLAN, {"previous_timing_protocol_sha256":sha256(FREEZE),
        "code_sha256":{k:sha256(k) for k in sources}, "checkpoints":base["checkpoint_receipts"],
        "prompt_and_suffix_sha256":{name:[digest(json.dumps(v).encode()).hexdigest() for v in pair]
                                     for name,pair in cases.items()},
        "gate":"Require the original PPL upper bounds in both domains and at least two "
               "of six pure-GEMM physical-vs-control timing upper endpoints below minus five percent.",
        "batch":1,"decode":DECODE,"rounds":ROUNDS,"prefill":"Triton restoration for both students and original native teacher",
        "decode_runtime":"Same paired Q/K CUDA Graph implementation for both students; native teacher",
        "cublas_workspace_config":WORKSPACE})
    return fixed,cases


def admitted():
    quality=read(REPORT/"quality.json")
    timing=read(RESULT)
    improve=[
        item["paired"]["cuda_ms"]["physical_vs"]["control"]["paired_95_percent"][1]
        for bench in timing["benchmarks"].values() for item in bench["isolated_qk_gemm"].values()
    ]
    return bool(quality["passes_old_teacher_gate"] and len(improve)==6 and
                sum(x < -MIN_GPU_GEMM_IMPROVEMENT_PERCENT for x in improve)>=2),improve


def compare(rows):
    rng=np.random.default_rng(20261219)
    picks=rng.integers(len(rows),size=(10_000,len(rows)))
    out={}
    for key in ("prefill_cuda_ms","prefill_wall_ms","decode_cuda_ms_per_step","decode_wall_ms_per_step","request_wall_ms"):
        data={n:np.array([row[n][key] for row in rows]) for n in ARMS}
        center={n:float(np.median(v)) for n,v in data.items()}
        changes={}
        for n in ("teacher","control"):
            delta=100*(np.median(data["physical"][picks],axis=1)/np.median(data[n][picks],axis=1)-1)
            changes[n]={"relative_percent":100*(center["physical"]/center[n]-1),
                        "paired_95_percent":np.quantile(delta,[.025,.975]).tolist()}
        out[key]={"center_ms":center,"physical_vs":changes}
    return out


@torch.inference_mode()
def run(device):
    plan,cases=freeze()
    proceed,values=admitted()
    result={"protocol_sha256":sha256(PLAN),"quality_sha256":sha256(REPORT/"quality.json"),
            "prefill_timing_sha256":sha256(RESULT),"admitted":proceed,"pure_gemm_upper_endpoint_percent":values}
    if not proceed:
        save(OUTPUT,result)
        print("request analysis gate failed", values, flush=True)
        return
    torch.cuda.set_device(device)
    torch.use_deterministic_algorithms(True)
    free,_=torch.cuda.mem_get_info(device)
    resident=free>=47*1024**3
    models={}
    compiled={}
    for role,path in zip(ARMS,PATHS,strict=True):
        verify(path/("source.json" if role=="teacher" else "mapping.json"),plan["checkpoints"][role])
        models[role]=load_checkpoint(path,device if resident else "cpu")
        if resident and role!="teacher":
            compiled[role]=CompactPairPrefill(models[role],batch=1)
    result.update(all_resident=resident,gpu_start=gpu_snapshot(device),cases={})
    for name,(prefix,suffix) in cases.items():
        inp=torch.tensor([prefix],device=device)
        continuation=torch.tensor([suffix],device=device)
        rounds=[]
        for i in range(-1,ROUNDS):
            order=ARMS[i%len(ARMS):]+ARMS[:i%len(ARMS)]
            observed={}
            for role in order:
                model=models[role]
                if not resident:
                    model.to(device)
                runtime=compiled.get(role)
                if runtime is None and role!="teacher":
                    runtime=CompactPairPrefill(model,batch=1)
                before=runtime.decode.replays if runtime else 0
                measured=measured_request(model,inp,continuation,runtime.active if runtime else nullcontext,device)
                measured["projection_pair_replays"]=runtime.decode.replays-before if runtime else 0
                if measured["projection_pair_replays"]!=(0 if role=="teacher" else DECODE*32):
                    raise ValueError("The 64-step request used a different Q/K decode runtime")
                observed[role]=measured
                if not resident:
                    del runtime
                    gc.collect()
                    model.to("cpu")
                    torch.cuda.empty_cache()
            if i>=0:
                rounds.append(observed)
        result["cases"][name]={"rounds":rounds,"paired":compare(rounds)}
        save(OUTPUT,result)
        print(name,result["cases"][name]["paired"],flush=True)
    result["gpu_end"]=gpu_snapshot(device)
    save(OUTPUT,result)


if __name__=="__main__":
    import os

    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step",choices=("freeze","run"))
    parser.add_argument("--device",default="cuda:4")
    args=parser.parse_args()
    torch.set_num_threads(4)
    if args.step=="freeze":
        freeze()
        print(sha256(PLAN))
    else:
        if os.environ.get("CUBLAS_WORKSPACE_CONFIG")!=WORKSPACE:
            raise ValueError("Use the frozen cuBLAS workspace")
        run(torch.device(args.device))
