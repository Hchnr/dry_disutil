"""Compare the two rank-384 OLMo checkpoints and dense with equally optimized B2 graphs."""

import argparse
import gc
from contextlib import ExitStack,nullcontext
from statistics import median
from time import perf_counter
from pathlib import Path

import torch

import bench_olmo_paired_parent_real_attention as current
from bench_olmo_vocab_tail_embedded_prefill import parity_trace,trace
from drydistill.compact_olmo3_b2 import CompactOlmo3B2Pairs
from drydistill.eval_data import sha256
from drydistill.eval_run import save
from drydistill.olmo3_b2_dynamic_native import CapturedOlmo3NativeB2Decode,CapturedOlmo3NativeB2Prefill
from drydistill.olmo_rope import olmo_layer_rope
from drydistill.qwen_vocab_subspace_runtime import without_eos

REPORT=current.ROOT/"matched_b2_graph"
LOCK,OUT=REPORT/"protocol.json",REPORT/"result.json"
GROUPS=(("teacher",current.CANDIDATE),("rank384",current.CANDIDATE))
POLICIES=("short_rank_b2","separate_rank_b2","native_qk_b2")


def freeze():
    if LOCK.exists():
        plan=current.prior.read(LOCK)
        for p,h in plan["sources_sha256"].items():
            current.prior.verify(Path(p),h)
        return plan
    old=current.freeze()
    inputs=[Path(__file__),Path(current.__file__),current.LOCK,current.LAYOUT,
            Path("src/drydistill/olmo3_b2_dynamic_native.py"),Path("src/drydistill/compact_olmo3_b2.py"),
            Path("src/drydistill/compact_decode_norm_batch.py"),Path("src/drydistill/olmo_paired_parent_runtime.py"),
            Path("src/drydistill/olmo_rope.py"),
            Path("reports/delta_geometry/math_delta_path_ffn128_b2_buffered/protocol.json")]
    REPORT.mkdir(parents=True,exist_ok=True)
    return current.prior.seal(LOCK,{
        **old,"sources_sha256":{str(p):sha256(p) for p in inputs},"prior_protocol":sha256(current.LOCK),
        "groups":[list(g) for g in GROUPS],"batch":2,"policies":list(POLICIES),
        "scopes":"Both checkpoint arms use a captured fixed prefill and a captured whole 31-step decode on "
                 "the original native BF16 SDPA DynamicCache. Decode carries greedy dependencies and copies "
                 "all logits for parity. Compact students have the exact sparse two-reference embedding "
                 "and try, in fixed order, batched short-rank and paired prefill; separate rank and native "
                 "compact prefill; then native compact Q/K throughout. Teacher always uses its original "
                 "dense projections in equally wide graph boundaries.",
        "precision":"Check a real forced trace, the same prefix rows flipped, and the original free trace "
                    "after reentry. Every full vocabulary BF16 vector, actual token ID, actual occupied "
                    "32-layer K/V prefix and continuation must be identical to each weight's own stock "
                    "eager SDPA trace for both rows. First exact policy for both same-card weights enters timing.",
        "timing":"Keep earlier real fixed continuations, lengths192 and640. Teacher and new, then old and new, "
                 "run as distinct twelve-pair opposite-order round sets with first two IDs synchronized "
                 "and the remainder bulk-delivered. Same ready CPU prefix IDs and resident device suffix "
                 "for both roles. No cross-schedule time ratios.",
        "placement":"Require >=34 GiB free to host each native pair. Use the separately authorized GPU5 "
                    "under its lease. The native B2 graph trial uses its own result while the GPU2 "
                    "B1 and eager B2 trial proceeds in its unchanged separate directory.",
    })


class Graph:
    def __init__(self,w,cpu,seed,policy):
        self.w=w
        self.model=w.model
        self.w.install(True)
        self.embed=None if w.fast is None else current.prior.PairedParentSparsePrefill(w.embedding,cpu.shape)
        pre=decode=nullcontext
        if w.fast is not None and policy!="native_qk_b2":
            short=policy=="short_rank_b2"
            self.compact=CompactOlmo3B2Pairs(self.model,short_rank=short,paired_prefill=short)
            decode=self.compact.active
            if short:
                pre=decode
        d=self.model.device
        torch.cuda.synchronize(d)
        start=perf_counter()
        memory=torch.cuda.memory_allocated(d)
        gpu=current.prior.common.upload(seed,d)
        self.prefill_graph=CapturedOlmo3NativeB2Prefill(self.model,gpu,pre)
        self.decode=CapturedOlmo3NativeB2Decode(self.model,gpu,current.STEPS-1,decode)
        torch.cuda.synchronize(d)
        self.creation={"ms":(perf_counter()-start)*1000,"allocated_bytes":torch.cuda.memory_allocated(d)-memory}

    def prefill(self,cpu):
        if self.embed is None:
            embedded=self.w.embedding(current.prior.common.upload(cpu,self.model.device))
        else:
            embedded=self.embed(cpu)
        return self.prefill_graph(embedded)

    def check(self,cpu,suffix):
        self.w.install(False)
        eager=current.prior.native_trace(self.model,current.prior.common.upload(cpu,self.model.device),suffix)
        self.w.install(True)
        return parity_trace(eager,trace(self.model,self.prefill,self.decode,cpu,suffix))

    def measure(self,cpu,suffix):
        device=self.model.device
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        memory=torch.cuda.memory_allocated(device)
        a,b,c=(torch.cuda.Event(enable_timing=True) for _ in range(3))
        t0=perf_counter()
        a.record()
        output=self.prefill(cpu)
        first=without_eos(output.logits,self.model.config.eos_token_id)
        b.record()
        first_ids=first.flatten().tolist()
        t1=perf_counter()
        _,generated=self.decode.replay(output,first,suffix)
        c.record()
        ids=first_ids+generated.flatten().tolist()
        end=perf_counter()
        return {"ttft_ms":(t1-t0)*1000,"wall_ms":(end-t0)*1000,"cuda_ms":a.elapsed_time(c),
                "ttft_cuda_ms":a.elapsed_time(b),"decode_ms_per_token":(end-t1)*1000/len(suffix),
                "decode_cuda_ms_per_token":b.elapsed_time(c)/len(suffix),
                "request_peak_extra_bytes":torch.cuda.max_memory_allocated(device)-memory,"ids":ids}


def process(weights,case,plan,device,checkpoint):
    cpu,forced=current.tensor_inputs(case,2,device)
    seed=cpu.flip(0).contiguous().pin_memory()
    foreign=forced.flip(1).contiguous()
    row={"gpu_before":current.prior.common.gpu_snapshot(device),"length":case["length"],"attempts":{}}
    for policy in POLICIES:
        graphs={role:Graph(w,cpu,seed,policy) for role,w in weights.items()}
        stages=(("forced",cpu,forced),("foreign_forced",seed,foreign),("free_reentered",cpu,None))
        proof={role:{key:g.check(x,y) for key,x,y in stages} for role,g in graphs.items()}
        qualified=all(current.proof_ok(q,2,case["length"]) for item in proof.values() for q in item.values())
        row["attempts"][policy]={"proof":proof,"qualified":qualified,"capture":{r:g.creation for r,g in graphs.items()}}
        print("B2 graph",case["length"],policy,qualified,flush=True)
        checkpoint(row)
        if qualified:
            row["mode"]=policy
            row["timing"]=current.time_arms(graphs,cpu,forced,proof,"forced",plan)
            return row
        del graphs
        gc.collect()
        torch.cuda.empty_cache()
    return row


@torch.inference_mode()
def run(device):
    if OUT.exists():
        raise FileExistsError(OUT)
    plan=freeze()
    torch.cuda.set_device(device)
    free=torch.cuda.mem_get_info(device)[0]
    if free<34*2**30:
        raise RuntimeError("B2 graph comparison requires a same-card two-model residency with at least 34 GiB")
    torch.use_deterministic_algorithms(True)
    for name,info in plan["models"].items():
        for filename,digest in info["sha256"].items():
            current.prior.verify(Path(info["path"])/filename,digest)
    result={"protocol_sha256":sha256(LOCK),"gpu_before":current.prior.common.gpu_snapshot(device),"groups":{}}
    for group in GROUPS:
        weights={label:current.Weight(label,plan["models"][label],device) for label in group}
        key="_".join(group)
        item={"storage":{r:current.prior.row_storage(w.model) for r,w in weights.items()},"cases":{}}
        result["groups"][key]=item
        with ExitStack() as state:
            for w in weights.values():
                state.enter_context(olmo_layer_rope(w.model))
            for name,case in plan["cases"].items():
                def update(row):
                    item["cases"][name]=row
                    save(OUT,result)
                row=process(weights,case,plan,device,update)
                row["gpu_after"]=current.prior.common.gpu_snapshot(device)
                update(row)
                print(key,name,row.get("mode"),row.get("timing",{}).get("paired",{}).get(
                    f"{current.CANDIDATE}_vs_teacher",{}).get("wall_ms"),flush=True)
                gc.collect()
                torch.cuda.empty_cache()
        del w,weights
        gc.collect()
        torch.cuda.empty_cache()
    result["gpu_final"]=current.prior.common.gpu_snapshot(device)
    save(OUT,result)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("freeze","run"))
    parser.add_argument("--device",default="cuda:2")
    args=parser.parse_args()
    if args.action=="freeze":
        freeze()
        print("frozen",sha256(LOCK),flush=True)
    else:
        run(torch.device(args.device))
