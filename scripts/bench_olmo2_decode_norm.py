"""Test paired Q/K RMS normalization after the existing exact restore fusion."""
import argparse
import gc
import os
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
from bench_olmo2_decode_fusion import bitwise, forced, free, layer_input
from bench_olmo2_whole_graph import Olmo2Decoder, PLAN as WHOLE, STEPS, WORKSPACE, checkpoint, freeze, measure
from bench_olmo_bpe_native import gpu_snapshot
from olmo2_physical_qk_alignment import read, seal

from drydistill.compact_decode_fusion import CompactDecodePairs
from drydistill.compact_decode_norm import CompactDecodeNormPairs
from drydistill.compact_projection_prefill import CompactPrefillRows
from drydistill.eval_data import sha256
from drydistill.eval_run import save

ROOT = Path("reports/query_compact/olmo2_decode_norm")
PARENT = Path("reports/query_compact/olmo2_decode_fusion/fusion.json")
LOCK = ROOT/"protocol.json"
OUT = ROOT/"result.json"
MODES = ("one_kernel","native_reductions")
ROLES = ("teacher","previous_restore","fused_norm")
ROUNDS = 6
ISOLATED_LAYERS = (0,15,31)


def protocol():
    parent, cases = freeze()
    evidence = read(PARENT)
    if "gpu_end" not in evidence or not evidence["admitted"]:
        raise ValueError("Expected the complete previous exact restoration experiment")
    p = seal(LOCK, {
        "whole_graph_protocol_sha256":sha256(WHOLE),"previous_exact_fusion_sha256":sha256(PARENT),
        "sources":{str(x):sha256(x) for x in (
            Path(__file__),Path("src/drydistill/compact_decode_norm.py"),
            Path("src/drydistill/compact_decode_fusion.py"),Path("scripts/bench_olmo2_decode_fusion.py"))},
        "fixed_checkpoints":parent["checkpoint_receipts"],"fixed_real_prefixes_and_continuations":parent["fixed_prompt_and_suffix"],
        "single_kernel":"Keep separate original Q/K GEMVs. Fuse FP32 rank sum, FP32 diagonal energy, BF16 energy slot, "
                        "restoration, full-width RMS reduction, gain and final BF16 rounding in a pair of CTAs.",
        "native_reductions":"Keep exact original FP32 repair reductions and BF16 energy slot. Produce restored FP32 squares "
                            "directly instead of allocating the dense BF16 projection. Keep native PyTorch mean and rsqrt; "
                            "fuse final restoration, scaling and gain writeback for Q/K in one kernel.",
        "selection":"Preorder one_kernel then native_reductions. Each must pass both real B1 per-layer after-norm bitwise "
                    "screens before capture and both prefixes' 65 fixed-position complete logits and 64 free IDs. "
                    "Time at most one passing candidate. No threshold changes.",
        "timing":"Same Flash KV, prefill and cached projections as the previous exact restore benchmark; native full teacher "
                 "also uses its whole graph. Six rotated paired 64-step force-replay rounds, batch 1.",
    })
    return p,parent,cases


def normalized_probe(runtime, activations):
    layers = {}
    for i,pair in enumerate(runtime.pairs):
        hidden = activations[i]
        prior = pair.direct(hidden)
        trial = pair.normalized(hidden)
        layers[str(i+1)] = [
            {"projection":role,"bitwise":bitwise(x,y),"changed_values":int((x.view(torch.int16)!=y.view(torch.int16)).sum()),
             "max_abs":float((x.float()-y.float()).abs().max())}
            for role,x,y in zip(("q","k"),prior,trial,strict=True)
        ]
    return layers


def pair_latency(pair, hidden, device):
    controls = {"previous_restore":pair.direct,"fused_norm":pair.normalized}
    graphs, output = {}, {}
    caller = torch.cuda.current_stream(device)
    for name,func in controls.items():
        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(caller)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.stream(stream):
            for _ in range(3):
                func(hidden)
        caller.wait_stream(stream)
        with torch.cuda.graph(graph,stream=stream):
            output[name] = func(hidden)
        graphs[name] = graph
    for graph in graphs.values():
        graph.replay()
    torch.cuda.synchronize(device)
    if any(not bitwise(a,b) for a,b in zip(*output.values(),strict=True)):
        raise ValueError("Exact isolated capture failed after the sealed screen")
    observations = []
    for i in range(9):
        order = tuple(graphs) if i%2==0 else tuple(reversed(graphs))
        values = {}
        for name in order:
            a,b = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
            a.record()
            for _ in range(32):
                graphs[name].replay()
            b.record()
            b.synchronize()
            values[name] = a.elapsed_time(b)/32
        observations.append(values)
    mids = {name:float(np.median([row[name] for row in observations])) for name in graphs}
    return {"medians_ms":mids,"change_percent":100*(mids["fused_norm"]/mids["previous_restore"]-1),"raw":observations}


def compare(rounds):
    rng = np.random.default_rng(20261219)
    indices = rng.integers(len(rounds),size=(10_000,len(rounds)))
    out = {}
    for field in rounds[0][ROLES[0]]:
        values = {r:np.asarray([row[r][field] for row in rounds]) for r in ROLES}
        medians = {r:float(np.median(x)) for r,x in values.items()}
        tail = values["fused_norm"]
        effects = {}
        for ref in ROLES[:-1]:
            old = values[ref]
            dist = 100*(np.median(tail[indices],axis=1)/np.median(old[indices],axis=1)-1)
            effects[ref] = {"change_percent":100*(medians["fused_norm"]/medians[ref]-1),
                            "paired_95_percent":np.quantile(dist,(.025,.975)).tolist()}
        out[field] = {"medians":medians,"fused_vs":effects}
    return out


@torch.inference_mode()
def run(device):
    plan,parent,cohorts = protocol()
    torch.cuda.set_device(device)
    torch.use_deterministic_algorithms(True)
    model = checkpoint("physical",device,parent)
    old_runtime = CompactDecodePairs(model)
    prefill = CompactPrefillRows(model).active
    with old_runtime.active():
        old = Olmo2Decoder(model)
    output = {"protocol_sha256":sha256(LOCK),"previous_fusion_sha256":sha256(PARENT),"gpu_start":gpu_snapshot(device),
              "tested":dict(),"physical_parameters":sum(p.numel() for p in model.parameters())}
    examples = {}
    for name,(prefix,suffix) in cohorts.items():
        tokens = torch.tensor(suffix,device=device).view(STEPS,1,1)
        positions = torch.arange(len(prefix),len(prefix)+STEPS,device=device,dtype=torch.int32).view(STEPS,1)
        inputs = layer_input(model,old,prefix,tokens[0],positions[0],prefill)
        reference = forced(old,prefix,tokens,positions,prefill)
        reference_free = free(old,prefix,positions,prefill)
        examples[name] = (prefix,tokens,positions,inputs,reference,reference_free)
    selected = None
    for mode in MODES:
        runtime = CompactDecodeNormPairs(model,one_kernel=mode=="one_kernel")
        mode_result = {"cases":{}}
        output["tested"][mode] = mode_result
        passed = True
        for name,(_,_,_,inputs,_,_) in examples.items():
            layers = normalized_probe(runtime,inputs)
            flags = [v["bitwise"] for layer in layers.values() for v in layer]
            mode_result["cases"][name] = {"after_norm_probe":layers,"bitwise_probe_count":sum(flags)}
            passed &= all(flags)
            print("normalized pair",mode,name,sum(flags),"/",len(flags),flush=True)
        if not passed:
            mode_result["stopped_at"] = "layer_probe"
            save(OUT,output)
            del runtime
            continue
        with runtime.active():
            graph = Olmo2Decoder(model)
        for name,(prefix,tokens,positions,_,reference,reference_free) in examples.items():
            after = forced(graph,prefix,tokens,positions,prefill)
            after_free = free(graph,prefix,positions,prefill)
            matches = [bitwise(a,b) for a,b in zip(reference,after,strict=True)]
            same = reference_free == after_free
            passed &= all(matches) and same
            mode_result["cases"][name].update(
                logits_bitwise=matches,relative_max_logit_abs_delta=float((reference.float()-after.float()).abs().max()),
                old_free_ids=reference_free,new_free_ids=after_free,exactness=all(matches) and same,
            )
            print("whole graph exactness",mode,name,sum(matches),same,flush=True)
        save(OUT,output)
        if passed:
            selected = mode
            break
        mode_result["stopped_at"] = "whole_graph"
        del graph,runtime
        gc.collect()
        torch.cuda.empty_cache()
    output["selected"] = selected
    if selected is None:
        output["gpu_end"] = gpu_snapshot(device)
        save(OUT,output)
        print("No candidate passed the frozen numerical gate",flush=True)
        return
    output["new_runtime_bytes"] = runtime.resident_extra_bytes
    save(OUT,output)
    teacher = checkpoint("teacher",device,parent)
    teacher_dec = Olmo2Decoder(teacher)
    arms = dict(zip(ROLES,((teacher_dec,nullcontext),(old,prefill),(graph,prefill)),strict=True))
    output["teacher_parameters"] = sum(p.numel() for p in teacher.parameters())
    for name,(prefix,tokens,positions,inputs,_,_) in examples.items():
        trials = []
        for i in range(-1,ROUNDS):
            offset = i % len(ROLES)
            order = ROLES[offset:] + ROLES[:offset]
            measured = {r:measure(*arms[r],prefix,tokens,positions) for r in order}
            if i >= 0:
                trials.append(measured)
        case = output["tested"][selected]["cases"][name]
        case.update(trials=trials,timing=compare(trials))
        case["isolated_normalized_pairs"] = {
            str(i+1):pair_latency(runtime.pairs[i],inputs[i],device) for i in ISOLATED_LAYERS}
        print("whole graph timings",name,case["timing"],flush=True)
        save(OUT,output)
    output["gpu_end"] = gpu_snapshot(device)
    save(OUT,output)
    print("complete",sha256(OUT),flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--device",default="cuda:4")
    args = cli.parse_args()
    torch.set_num_threads(4)
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != WORKSPACE:
        raise ValueError("Use the frozen CUDA workspace")
    run(torch.device(args.device))
