"""Held-out native causal prefill graphs with equal teacher/student decode graphs."""

import argparse
import gc
from contextlib import ExitStack, nullcontext
from hashlib import sha256 as digest
from pathlib import Path
from statistics import median
from time import perf_counter

import torch
import bench_olmo_vocab_tail_dynamic_rollout as selection
from bench_olmo_bpe_native import gpu_snapshot
from bench_olmo_vocab_tail_fused_decode import LOCK as SOURCE_LOCK, OUT as SOURCE_OUT, touch_graph
from bench_olmo_vocab_tail_qk_transfer import METRICS, relative
from bench_qwen15b_compiled_subspace import row_storage
from compression_nll import load_checkpoint
from eval_olmo_vocab_tail_sides import read, seal, verify

from drydistill.compact_olmo3_short_rank import CompactOlmo3ShortRankPairs
from drydistill.compact_projection_runtime import CompactProjectionRuntime
from drydistill.eval_data import sha256
from drydistill.eval_run import save
from drydistill.olmo3_dynamic_rollout import CapturedOlmo3DynamicDecode
from drydistill.olmo3_embedded_prefill_graph import CapturedOlmo3EmbeddedPrefill
from drydistill.olmo3_fused_dynamic_rollout import CapturedOlmo3FusedDynamicDecode
from drydistill.olmo_rope import olmo_layer_rope
from drydistill.olmo_vocab_tail import load_vocab_tail
from drydistill.qwen_vocab_subspace_runtime import SingleTokenSubspaceInput, without_eos

ROOT = SOURCE_LOCK.parent.with_name("olmo3_vocab_tail_embedded_prefill")
LOCK, OUT = ROOT / "protocol.json", ROOT / "result.json"
OLD_PROTOCOL = "067bf6acebd44cf31dfdc03618ef297ffbd0751a444448913774d17316f02aca"
OLD_RESULT = "d9fd9f54df1cf6371f11a95c3238aa2a560d999fe2b88f0a990c671bd97ecc2a"
NAMESPACE = "drydistill/olmo3-vocab-tail-embedded-causal-prefill-v1/"
ARMS = ("teacher_eager","teacher_graph","student_eager","student_graph")
ROTATIONS = tuple(ARMS[i:] + ARMS[:i] for i in range(len(ARMS)))
ORDERS = tuple(o for r in ROTATIONS for o in (r,r[::-1])) * 2


def freeze():
    verify(SOURCE_LOCK,OLD_PROTOCOL)
    verify(SOURCE_OUT,OLD_RESULT)
    previous=read(SOURCE_LOCK)
    result=read(SOURCE_OUT)
    if result["protocol_sha256"]!=OLD_PROTOCOL or not all(x["qualified"] for x in result["cases"].values()):
        raise ValueError("Expected the accepted exact short-rank graphs")
    oldpaths=[SOURCE_LOCK,SOURCE_LOCK.parent.with_name("olmo3_vocab_tail_mask_exact_rollout")/"protocol.json"]
    exclude=read(selection.BASE_LOCK)
    for p in oldpaths:
        for case in read(p)["cases"].values():
            exclude["cases"].extend((case["measured"],case["seed"]))
    namespace=selection.NAMESPACE
    try:
        selection.NAMESPACE=NAMESPACE
        cases=selection.new_cases(exclude)
    finally:
        selection.NAMESPACE=namespace
    files=[Path(__file__),SOURCE_OUT,*oldpaths,selection.BASE_LOCK,selection.C4,selection.PG,
           Path("src/drydistill/olmo3_embedded_prefill_graph.py"),
           Path("src/drydistill/olmo3_fused_dynamic_rollout.py"),
           Path("src/drydistill/olmo3_dynamic_rollout.py"),
           Path("src/drydistill/qwen_vocab_subspace_runtime.py"),
           Path("src/drydistill/compact_projection_runtime.py")]
    ROOT.mkdir(parents=True,exist_ok=True)
    return seal(LOCK,{
        **{k:previous[k] for k in ("student","teacher","steps_including_first","bootstrap","batch")},
        "source_sha256":{str(p):sha256(p) for p in files},
        "cases":cases,"namespace":NAMESPACE,"orders":[list(o) for o in ORDERS],"warmup":2,
        "candidate":"For both physical weights, measure ordinary vocabulary lookup on every request, followed "
                    "by graph-captured native initial causal SDPA under explicit eager-equivalent mask mapping. "
                    "Return graph-owned initial DynamicCache to the original decode graph's copy-only interface. "
                    "Use actual resident student compact Q/K prefill and existing short-rank student decode.",
        "precision":"Both weights, ordinary prefill versus captured embedded-body prefill. Same forced "
                    "and free 32 BF16 vocabulary vectors, all IDs, all visible prefill and post-continuation "
                    "K/V bytes. Repeat with different same-length input, then original input to test reentrancy.",
        "timing":"Common native-mask whole decode graph per weight. Four arms, same host first-ID sync and "
                 "bulk completion for 31 tokens. Same raw native embedding on both prefill policies. Isolate "
                 "prefill-only eager vs capture with independent 16 paired rounds after parity. Report graph "
                 "memory and setup separate from measured requests.",
    })


def cache_sha(cache):
    return [tuple(digest(x.contiguous().view(torch.uint8).cpu().numpy()).hexdigest()
                  for x in (layer.keys,layer.values)) for layer in cache.layers]


def trace(model, prefill, decode, prefix, suffix):
    output=prefill(prefix)
    logits=output.logits.clone()
    first=without_eos(logits,model.config.eos_token_id)
    prefix_cache=cache_sha(output.past_key_values)
    scores,ids=decode.replay(output,first,suffix)
    return {
        "logits":torch.cat((logits[None],scores)).cpu(),
        "ids":torch.cat((first[None],ids)).cpu(),
        "prefix_cache":prefix_cache,"final_cache":cache_sha(decode.final_cache),
        "prefix_length":output.past_key_values.get_seq_length(),
        "final_length":decode.final_cache.get_seq_length(),
    }


def parity_trace(a,b):
    left,right=a["logits"],b["logits"]
    if left.dtype!=torch.bfloat16 or right.dtype!=torch.bfloat16 or left.shape!=right.shape:
        raise ValueError("Wrong original full-vocabulary shape")
    exact=(left.view(torch.int16)==right.view(torch.int16)).flatten(1).all(1)
    out={"positions":len(exact),"exact_positions":int(exact.sum()),"exact_by_position":exact.tolist(),
         "same_ids":a["ids"].equal(b["ids"]),"old_ids":a["ids"].flatten().tolist(),
         "new_ids":b["ids"].flatten().tolist(),"max_abs_logit":float((left.float()-right.float()).abs().max()),
         "prefix_exact_layers":sum(x==y for x,y in zip(a["prefix_cache"],b["prefix_cache"],strict=True)),
         "final_exact_layers":sum(x==y for x,y in zip(a["final_cache"],b["final_cache"],strict=True)),
         "cache_sha256":{phase:{"eager":a[phase],"graph":b[phase]} for phase in ("prefix_cache","final_cache")},
         "lengths":{f"{p}_{x}":z[p] for p in ("prefix_length","final_length") for x,z in (("eager",a),("graph",b))}}
    out["exact"]= (out["positions"]==out["exact_positions"] and out["same_ids"]
                   and out["prefix_exact_layers"]==out["final_exact_layers"]==32
                   and a["prefix_length"]==b["prefix_length"] and a["final_length"]==b["final_length"])
    return out


def timing(model,prefill,decode,prefix,suffix):
    start,first_event,finish=(torch.cuda.Event(enable_timing=True) for _ in range(3))
    device=model.device
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    memory=torch.cuda.memory_allocated(device)
    t0=perf_counter()
    start.record()
    output=prefill(prefix)
    first=without_eos(output.logits,model.config.eos_token_id)
    first_event.record()
    first_id=first.item()
    t1=perf_counter()
    record={"ttft_ms":(t1-t0)*1000,"ttft_cuda_ms":start.elapsed_time(first_event),"first_id":first_id}
    if suffix is None:
        return record
    _scores,ids=decode.replay(output,first,suffix)
    finish.record()
    tail=ids.flatten().tolist()
    t2=perf_counter()
    interval=first_event.elapsed_time(finish)
    record.update(decode_ms_per_token=(t2-t1)*1000/len(suffix),wall_ms=(t2-t0)*1000,
                  decode_cuda_ms_per_token=interval/len(suffix),cuda_ms=start.elapsed_time(finish),
                  request_peak_extra_bytes=torch.cuda.max_memory_allocated(device)-memory,ids=[first_id,*tail])
    return record


def measure_graph_creation(model,seed,scope):
    device=model.device
    torch.cuda.synchronize(device)
    allocated,reserved=torch.cuda.memory_allocated(device),torch.cuda.memory_reserved(device)
    t0=perf_counter()
    result=CapturedOlmo3EmbeddedPrefill(model,seed,scope)
    torch.cuda.synchronize(device)
    return result,{"setup_ms":(perf_counter()-t0)*1000,"allocated_bytes":torch.cuda.memory_allocated(device)-allocated,
                   "reserved_bytes":torch.cuda.memory_reserved(device)-reserved}


def summary(rows, fields, boot):
    pairs=(("teacher_graph","teacher_eager"),("student_graph","student_eager"),
           ("student_eager","teacher_eager"),("student_graph","teacher_graph"))
    return {
        "median":{r:{k:median(x[r][k] for x in rows) for k in fields} for r in ARMS},
        "contrasts":{f"{a}_vs_{b}":{k:relative(rows,a,b,k,boot) for k in fields} for a,b in pairs},
    }


@torch.inference_mode()
def run(device):
    if OUT.exists():
        raise FileExistsError(OUT)
    plan=freeze()
    torch.cuda.set_device(device)
    torch.use_deterministic_algorithms(True)
    record={"protocol_sha256":sha256(LOCK),"gpu_start":gpu_snapshot(device),"cases":{}}
    for role in ("teacher","student"):
        for name,expected in plan[role]["sha256"].items():
            verify(Path(plan[role]["path"])/name,expected)
    if torch.cuda.mem_get_info(device)[0] < 34 * 2**30:
        raise RuntimeError("Need 34 GiB free for both checkpoints and matched graph pools")
    s=load_vocab_tail(Path(plan["student"]["path"]),device)
    s.set_input_embeddings(SingleTokenSubspaceInput(s.get_input_embeddings()))
    old=CompactProjectionRuntime(s)
    short=CompactOlmo3ShortRankPairs(s)
    t=load_checkpoint(Path(plan["teacher"]["path"]),device)
    models={"teacher":t,"student":s}
    scopes={"teacher":nullcontext,"student":old.active}
    def native_prefills(model,scope):
        def invoke(tokens):
            with scope():
                return model(input_ids=tokens,use_cache=True,logits_to_keep=1)
        return invoke

    for role, model in models.items():
        if model.dtype!=torch.bfloat16 or sum(p.numel() for p in model.parameters())!=plan[role]["params"]:
            raise ValueError("Wrong original weights or dtype")
    record["storage_bytes"]={k:row_storage(m) for k,m in models.items()}
    print("both frozen weights verified",flush=True)
    with ExitStack() as stack:
        for model in models.values():
            stack.enter_context(olmo_layer_rope(model))
        for name,case in plan["cases"].items():
            n=case["length"]
            prefix=torch.tensor(case["measured"]["ids"][:n],device=device)[None]
            suffix=torch.tensor(case["measured"]["ids"][n:],device=device).reshape(-1,1,1)
            seed=torch.tensor(case["seed"]["ids"][:n],device=device)[None]
            if prefix.equal(seed) or len(suffix)!=plan["steps_including_first"]-1:
                raise ValueError("Expected distinct fixed graph seed and recorded real continuation")
            item={"context":n,"id":case["measured"]["id"],"seed_id":case["seed"]["id"],
                  "gpu_before":gpu_snapshot(device),"proof":{},"capture":{},"qualified":False}
            record["cases"][name]=item
            prefills,decodes={},{}
            for role,model in models.items():
                method=CapturedOlmo3FusedDynamicDecode if role=="student" else CapturedOlmo3DynamicDecode
                decode,decode_cost=touch_graph(method,model,seed,len(suffix),short if role=="student" else None)
                graph,graph_cost=measure_graph_creation(model,seed,scopes[role])
                prefills.update({f"{role}_eager":native_prefills(model,scopes[role]),f"{role}_graph":graph})
                decodes[role]=decode
                item["capture"][role]={"decode":decode_cost,"prefill":graph_cost}
                baseline=prefills[f"{role}_eager"]
                item["proof"][role]={
                    label:parity_trace(trace(model,baseline,decode,tokens,force),trace(model,graph,decode,tokens,force))
                    for label,tokens,force in (("forced",prefix,suffix),("foreign_seed",seed,suffix),
                                                ("free_after_foreign_seed",prefix,None))}
                print("gate",name,role,{k:(v["exact_positions"],v["prefix_exact_layers"],v["final_exact_layers"],v["exact"])
                                        for k,v in item["proof"][role].items()},flush=True)
                save(OUT,record)
            item["qualified"]=all(x["exact"] for each in item["proof"].values() for x in each.values())
            if item["qualified"]:
                for stage,force in (("first",None),("request",suffix)):
                    rows=[]
                    warm=(ORDERS[-1],ORDERS[-2])
                    for repeat,order in enumerate((*warm,*ORDERS)):
                        row={"order":list(order)}
                        for arm in order:
                            role=arm.split("_")[0]
                            row[arm]=timing(models[role],prefills[arm],decodes[role],prefix,force)
                        value="ids" if force is not None else "first_id"
                        if any(row[r+"_eager"][value]!=row[r+"_graph"][value] for r in models):
                            raise ValueError("Matched same-weight delivery changed in timing")
                        if repeat>=plan["warmup"]:
                            rows.append(row)
                    fields=METRICS if force is not None else ("ttft_ms","ttft_cuda_ms")
                    item[stage]={"rows":rows,**summary(rows,fields,plan["bootstrap"])}
                    print("timing",name,stage,{k:round(z[fields[0]],2) for k,z in item[stage]["median"].items()},flush=True)
                    save(OUT,record)
            item["gpu_after"]=gpu_snapshot(device)
            save(OUT,record)
            del prefills,decodes,baseline,graph,decode
            gc.collect()
            torch.cuda.empty_cache()
    record["gpu_final"]=gpu_snapshot(device)
    save(OUT,record)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("freeze","run"))
    parser.add_argument("--device",default="cuda:2")
    args=parser.parse_args()
    if args.action=="freeze":
        freeze()
    else:
        run(torch.device(args.device))
