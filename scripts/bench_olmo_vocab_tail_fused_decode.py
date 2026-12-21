"""Independent exact dynamic-graph benchmark of paired short-rank OLMo 3 decoding."""

import argparse
import gc
from contextlib import ExitStack, nullcontext
from itertools import permutations
from pathlib import Path
from statistics import median
from time import perf_counter

import torch
import bench_olmo_vocab_tail_dynamic_rollout as selection
from bench_olmo_bpe_native import gpu_snapshot
from bench_olmo_vocab_tail_qk_transfer import METRICS, relative
from bench_olmo_vocab_tail_sides import qualify
from bench_qwen15b_compiled_subspace import graph_trace, measure, parity, row_storage, wall_token_trace
from compression_nll import load_checkpoint
from eval_olmo_vocab_tail_sides import read, seal, verify
from profile_olmo_vocab_tail_graph_decode import LOCK as PROFILE_LOCK, OUT as PROFILE, collect_hiddens, kernels

from drydistill.compact_olmo3_short_rank import CompactOlmo3ShortRankPairs
from drydistill.compact_projection_runtime import CompactProjectionRuntime
from drydistill.eval_data import sha256
from drydistill.eval_run import save
from drydistill.olmo3_dynamic_rollout import CapturedOlmo3DynamicDecode
from drydistill.olmo3_fused_dynamic_rollout import CapturedOlmo3FusedDynamicDecode
from drydistill.olmo_rope import olmo_layer_rope
from drydistill.olmo_vocab_tail import load_vocab_tail
from drydistill.qwen_vocab_subspace_runtime import SingleTokenSubspaceInput

ROOT = PROFILE_LOCK.parent.with_name("olmo3_vocab_tail_fused_decode")
LOCK, OUT = ROOT / "protocol.json",ROOT / "result.json"
OLD = PROFILE_LOCK.parent.with_name("olmo3_vocab_tail_mask_exact_rollout")
NAMESPACE = "drydistill/olmo3-vocab-tail-fused-decode-v1/"
ARMS = ("teacher_graph","base_graph","fused_graph")
ORDERS = tuple(permutations(ARMS)) * 2
LAYERS = (0,15,31)


def freeze():
    profile = read(PROFILE)
    if profile["protocol_sha256"] != sha256(PROFILE_LOCK) or len(profile["cases"]) != 2 or not all(
        c["qualified"] and c["qk_share_of_body_gap"] is not None and c["qk_share_of_body_gap"] >= .5
        and all(all(y["exact"]) for probes in c["local"].values() for y in probes.values())
        for c in profile["cases"].values()
    ):
        raise ValueError("The locked diagnostic must identify Q/K as at least half the first-step positive gap")
    previous = read(OLD/"protocol.json")
    excluded = read(selection.BASE_LOCK)
    for case in previous["cases"].values():
        excluded["cases"].extend((case["measured"],case["seed"]))
    old_namespace = selection.NAMESPACE
    try:
        selection.NAMESPACE = NAMESPACE
        cases = selection.new_cases(excluded)
    finally:
        selection.NAMESPACE = old_namespace
    files = [Path(__file__),PROFILE_LOCK,PROFILE,OLD/"protocol.json",OLD/"result.json",
             selection.BASE_LOCK,selection.C4,selection.PG,
             Path("src/drydistill/olmo3_fused_dynamic_rollout.py"),
             Path("src/drydistill/compact_olmo3_short_rank.py"),Path("src/drydistill/compact_olmo3_energy.py"),
             Path("src/drydistill/compact_decode_norm.py"),Path("src/drydistill/olmo3_dynamic_rollout.py"),
             Path("src/drydistill/qwen_vocab_subspace_runtime.py")]
    ROOT.mkdir(parents=True,exist_ok=True)
    return seal(LOCK,{
        **{key:previous[key] for key in ("teacher","student","steps_including_first","bootstrap","batch")},
        "source_sha256":{str(p):sha256(p) for p in files},
        "cases":cases,"selection_namespace":NAMESPACE,"orders":[list(o) for o in ORDERS],"warmup":2,
        "candidate":"Single fixed B1 CompactOlmo3ShortRankPairs in the existing exact native-mask DynamicCache "
                    "graph. Old and candidate use the same BF16 thin GEMVs and FP32 RMS means. Precompute "
                    "diagonal squares, share hidden squares, inverse-map restoration and fuse RMS writeback, "
                    "preserving original BF16 energy roundoff. Prefill unchanged, no new weights or masks.",
        "precision":"For each genuinely new measured prefix, compare native teacher vs teacher graph, native "
                    "compact student vs original student graph, and original student graph vs fused student "
                    "graph. Require all vocabulary BF16 vectors, forced and free IDs, and occupied KV bytes. "
                    "Also preserve normalized Q/K on three actual previously untimed layer states.",
        "timing":"Balance all three full graph arms on the same shared H100. Native prefill unchanged, "
                 "first host token delivered before bulk returning the remaining 31. Report paired request "
                 "and decode medians, +5% reference upper bound, graph creation and allocation separately.",
    })


def touch_graph(build, model, seed, n, paired=None):
    device=model.device
    torch.cuda.synchronize(device)
    memory=(torch.cuda.memory_allocated(device),torch.cuda.memory_reserved(device))
    t0=perf_counter()
    options=() if paired is None else (paired,)
    graph=build(model,seed,n,*options)
    torch.cuda.synchronize(device)
    now=(torch.cuda.memory_allocated(device),torch.cuda.memory_reserved(device))
    return graph, {"setup_ms":1000*(perf_counter()-t0),"extra_allocated_bytes":now[0]-memory[0],
                   "extra_reserved_bytes":now[1]-memory[1],"final_seq_len":graph.final_cache.get_seq_length()}


def graphs_for(model, seed, n, paired):
    a,x=touch_graph(CapturedOlmo3DynamicDecode,model,seed,n)
    b,y=touch_graph(CapturedOlmo3FusedDynamicDecode,model,seed,n,paired)
    return a,b,x,y


def conditions(model, scope, prefix, suffix, baseline, candidate=None):
    proof={}
    for policy,forced in (("forced",suffix),("free",None)):
        with scope():
            native=wall_token_trace(model,prefix,forced)
            dense_graph=graph_trace(baseline,model,prefix,forced)
            proof[policy]={"native_vs_base_graph":parity(native,dense_graph)}
            if candidate is not None:
                next_graph=graph_trace(candidate,model,prefix,forced)
                proof[policy]["base_vs_fused_graph"]=parity(dense_graph,next_graph)
    return proof


def local(model, scope, short, prefix, token):
    result={}
    for i,h in collect_hiddens(model,scope,prefix,token).items():
        a=model.model.layers[i].self_attn
        baseline=lambda: (a.q_norm(a.q_proj(h)),a.k_norm(a.k_proj(h)))
        candidate=lambda: short.pairs[i].normalized(h)
        ref,trial=baseline(),candidate()
        exact=[x.view(torch.int16).equal(y.view(torch.int16)) for x,y in zip(ref,trial,strict=True)]
        result[str(i+1)]={"exact":exact}
        if i==15:
            result[str(i+1)]["kernel_trace"]={"base":kernels(baseline,h.device),"fused":kernels(candidate,h.device)}
    return result


def stats(rows, boot):
    return {"median":{r:{k:median(x[r][k] for x in rows) for k in METRICS} for r in ARMS},
            "contrasts":{f"{b}_vs_{a}":{k:relative(rows,b,a,k,boot) for k in METRICS}
                         for b,a in (("base_graph","teacher_graph"),("fused_graph","base_graph"),
                                     ("fused_graph","teacher_graph"))}}


@torch.inference_mode()
def run(device):
    if OUT.exists():
        raise FileExistsError(OUT)
    plan=freeze()
    torch.cuda.set_device(device)
    torch.use_deterministic_algorithms(True)
    record={"protocol_sha256":sha256(LOCK),"gpu_start":gpu_snapshot(device),"cases":{}}
    for role in ("student","teacher"):
        for name,expected in plan[role]["sha256"].items():
            verify(Path(plan[role]["path"])/name,expected)
    if torch.cuda.mem_get_info(device)[0] < 34*2**30:
        raise RuntimeError("Need 34 GiB to keep both weights and matched dynamic graph pools resident")
    student=load_vocab_tail(Path(plan["student"]["path"]),device)
    student.set_input_embeddings(SingleTokenSubspaceInput(student.get_input_embeddings()))
    compact=CompactProjectionRuntime(student)
    paired=CompactOlmo3ShortRankPairs(student)
    teacher=load_checkpoint(Path(plan["teacher"]["path"]),device)
    models={"teacher_graph":teacher,"base_graph":student,"fused_graph":student}
    scopes={"teacher_graph":nullcontext,"base_graph":compact.active,"fused_graph":compact.active}
    for role,m in (("teacher",teacher),("student",student)):
        if m.dtype!=torch.bfloat16 or sum(x.numel() for x in m.parameters()) != plan[role]["params"]:
            raise ValueError("Unexpected checkpoint or dtype")
    record["storage_bytes"]={"teacher":row_storage(teacher),"student":row_storage(student)}
    record["paired_resident_extra_bytes"]=paired.resident_extra_bytes
    print("models loaded, paired resident extra bytes",paired.resident_extra_bytes,flush=True)
    with ExitStack() as stack:
        for model in (teacher,student):
            stack.enter_context(olmo_layer_rope(model))
        for cohort,case in plan["cases"].items():
            n=case["length"]
            prefix=torch.tensor(case["measured"]["ids"][:n],device=device)[None]
            suffix=torch.tensor(case["measured"]["ids"][n:],device=device).reshape(-1,1,1)
            seed=torch.tensor(case["seed"]["ids"][:n],device=device)[None]
            if len(suffix)!=plan["steps_including_first"]-1 or seed.equal(prefix):
                raise ValueError("Expected the frozen actual suffix and distinct graph seed")
            row={"context":n,"id":case["measured"]["id"],"seed_id":case["seed"]["id"],
                 "gpu_before":gpu_snapshot(device),"local":local(student,compact.active,paired,prefix,suffix[0])}
            record["cases"][cohort]=row
            graph_t,c_t=touch_graph(CapturedOlmo3DynamicDecode,teacher,seed,len(suffix))
            old,new,c_old,c_new=graphs_for(student,seed,len(suffix),paired)
            row["capture"]={"teacher_graph":c_t,"base_graph":c_old,"fused_graph":c_new}
            row["proof"]={"teacher":conditions(teacher,nullcontext,prefix,suffix,graph_t),
                          "student":conditions(student,compact.active,prefix,suffix,old,new)}
            row["qualified"]=all(all(x["exact"]) for x in row["local"].values()) and all(
                qualify(c) for role in row["proof"].values() for policy in role.values() for c in policy.values())
            print("gate",cohort,row["qualified"],{role:{p:{k:x["bitwise_positions"] for k,x in c.items()}
                                                 for p,c in rows.items()} for role,rows in row["proof"].items()},flush=True)
            save(OUT,record)
            if row["qualified"]:
                graph={"teacher_graph":graph_t,"base_graph":old,"fused_graph":new}
                times=[]
                for repeat,order in enumerate([ORDERS[-1],ORDERS[-2],*ORDERS]):
                    t={"order":list(order)}
                    for role in order:
                        with scopes[role]():
                            t[role]=measure(models[role],prefix,suffix,graph[role],device)
                    if t["base_graph"]["ids"]!=t["fused_graph"]["ids"]:
                        raise ValueError("Same-weight delivered tokens shifted during latency replay")
                    if repeat>=plan["warmup"]:
                        times.append(t)
                row["rows"]=times
                row["stats"]=stats(times,plan["bootstrap"])
                print("wall",cohort,{r:round(v["wall_ms"],2) for r,v in row["stats"]["median"].items()},flush=True)
                del graph
            row["gpu_after"]=gpu_snapshot(device)
            save(OUT,record)
            del graph_t,old,new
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
