"""Isolate original and paired Q/K restoration on real layer inputs."""

import argparse
from contextlib import ExitStack
from pathlib import Path
from statistics import median
from time import perf_counter

import torch
from bench_olmo_bpe_native import gpu_snapshot
from bench_olmo_vocab_tail_pair_prefill import (LOCK as MAIN_LOCK, ROOT, bitwise, freeze as main_freeze)
from bench_olmo_vocab_tail_qk_transfer import relative
from eval_olmo_vocab_tail_sides import seal, verify

from drydistill.compact_olmo3_prefill_pair_restore import CompactOlmo3PrefillPairRestore
from drydistill.compact_projection_runtime import CompactProjectionRuntime
from drydistill.eval_data import sha256
from drydistill.eval_run import save
from drydistill.olmo_rope import olmo_layer_rope
from drydistill.olmo_vocab_tail import load_vocab_tail
from drydistill.qwen_vocab_subspace_runtime import SingleTokenSubspaceInput

LOCAL_LOCK, LOCAL_RESULT = ROOT / "local_protocol.json", ROOT / "local_result.json"
LAYERS = (0,15,31)
ROUNDS = 12
BLOCK = 16


def freeze():
    experiment = main_freeze()
    return seal(LOCAL_LOCK,{
        "source_sha256": {str(p):sha256(p) for p in (MAIN_LOCK,Path(__file__))},
        **{key:experiment[key] for key in ("student","cases","bootstrap")},
        "layers_one_based":[i+1 for i in LAYERS],
        "rounds":ROUNDS, "calls_per_round":BLOCK,
        "measurement":"Use actual hidden states from only the reserved original prefill; preserve native norm, "
                      "two Q/K GEMMs and projection sizes. Confirm raw and RMS-normalized Q/K bitwise. "
                      "Compare separately captured same-size isolated CUDA graphs and eager runtime. "
                      "Count kernel dispatch via a single Kineto trace on layer 16.",
    })


def save_inputs(model, scope, ids):
    inputs = {}

    def attach(index):
        def hook(_module, args):
            inputs[index] = args[0].clone()
        return hook

    with ExitStack() as stack:
        stack.enter_context(scope())
        for i in LAYERS:
            q = model.model.layers[i].self_attn.q_proj
            stack.callback(q.register_forward_pre_hook(attach(i)).remove)
        model(input_ids=ids, use_cache=True, logits_to_keep=1)
    return inputs


def local_call(pair, attention, hidden):
    q = pair.project_q(hidden)
    norm_q = attention.q_norm(q)
    k = pair.project_k(hidden)
    norm_k = attention.k_norm(k)
    return q,k,norm_q,norm_k


def capture(fn, device):
    caller = torch.cuda.current_stream(device)
    side = torch.cuda.Stream(device=device)
    side.wait_stream(caller)
    with torch.cuda.stream(side):
        for _ in range(2):
            fn()
    caller.wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=side):
        evidence = fn()
    graph.replay()
    return graph,evidence


def times(fn, device):
    before,after = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    torch.cuda.synchronize(device)
    t0 = perf_counter()
    before.record()
    for _ in range(BLOCK):
        fn()
    after.record()
    after.synchronize()
    return {"cuda_us":1000*before.elapsed_time(after)/BLOCK,"wall_us":1e6*(perf_counter()-t0)/BLOCK}


def trace_kernels(fn, device):
    try:
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                 torch.profiler.ProfilerActivity.CUDA]) as p:
            fn()
            torch.cuda.synchronize(device)
        events = p.events()
        kernels = [e.name for e in events if e.device_type == torch.autograd.DeviceType.CUDA]
        launches = [e.name for e in events if e.name.startswith(("cudaLaunch","cuLaunch"))]
        return {"gpu_ops":kernels,"cpu_launches":launches}
    except RuntimeError as exc:
        return {"error":str(exc)}


def audit(attention, h, original, paired, layer, bootstrap):
    roles = ("base","paired")
    funcs = {"base":lambda:local_call(original,attention,h),"paired":lambda:local_call(paired,attention,h)}
    graphs, results = {},{}
    for role in roles:
        graphs[role],results[role] = capture(funcs[role],h.device)
    torch.cuda.synchronize(h.device)
    # Compare the original graph and candidate graph to original eager, before timing.
    baseline = funcs["base"]()
    keys = ("raw_q","raw_k","norm_q","norm_k")
    result = {"projection_exact": {
        role:{k:bitwise(ref,value) for k,ref,value in zip(keys,baseline,results[role],strict=True)}
        for role in roles}}
    if not all(all(check.values()) for check in result["projection_exact"].values()):
        return result
    for policy in ("graph","eager"):
        operations = {k:graphs[k].replay for k in roles} if policy == "graph" else funcs
        rows = []
        for i in range(ROUNDS):
            order = roles if i % 2 == 0 else roles[::-1]
            rows.append({k:times(operations[k],h.device) for k in order})
        result[policy] = {"rows":rows,
                           "median":{k:{m:median(row[k][m] for row in rows) for m in rows[0][k]} for k in roles},
                           "paired_vs_base":{m:relative(rows,"paired","base",m,bootstrap) for m in ("cuda_us","wall_us")}}
    if layer == 15:
        result["kineto"] = {role:trace_kernels(fn,h.device) for role,fn in funcs.items()}
    return result


@torch.inference_mode()
def run(device):
    if LOCAL_RESULT.exists():
        raise FileExistsError(LOCAL_RESULT)
    plan = freeze()
    torch.cuda.set_device(device)
    torch.use_deterministic_algorithms(True)
    target = Path(plan["student"]["path"])
    for name, digest in plan["student"]["sha256"].items():
        verify(target/name,digest)
    if torch.cuda.mem_get_info(device)[0] < 17*2**30:
        raise RuntimeError("Need room for the physical student and native prefill activations")
    result = {"protocol_sha256":sha256(LOCAL_LOCK),"gpu_start":gpu_snapshot(device),"cases":{}}
    model = load_vocab_tail(target,device)
    model.set_input_embeddings(SingleTokenSubspaceInput(model.get_input_embeddings()))
    base = CompactProjectionRuntime(model)
    paired = CompactOlmo3PrefillPairRestore(model)
    with olmo_layer_rope(model):
        for case in plan["cases"]:
            ids = torch.tensor(case["ids"][:case["context"]],device=device)[None]
            captured = save_inputs(model,base.active,ids)
            outputs = {}
            result["cases"][case["id"]] = outputs
            for i,h in captured.items():
                attn = model.model.layers[i].self_attn
                outputs[str(i+1)] = audit(attn,h,base.prefill.pairs[i],paired.pairs[i],i,plan["bootstrap"])
                print("local",case["id"],i+1,outputs[str(i+1)].get("graph",{}).get("paired_vs_base",{}),flush=True)
                save(LOCAL_RESULT,result)
    result["gpu_final"] = gpu_snapshot(device)
    save(LOCAL_RESULT,result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device",default="cuda:2")
    run(torch.device(parser.parse_args().device))
