"""Validate paired compact restoration against the exact original whole graph."""
import argparse
import os
from contextlib import ExitStack, nullcontext
from pathlib import Path

import numpy as np
import torch
from bench_olmo2_whole_graph import Olmo2Decoder, PLAN as PRIOR, STEPS, WORKSPACE, checkpoint, freeze, measure
from bench_olmo_bpe_native import gpu_snapshot
from olmo2_physical_qk_alignment import read, seal

from drydistill.compact_decode_fusion import CompactDecodePairs
from drydistill.compact_projection_prefill import CompactPrefillRows
from drydistill.eval_data import sha256
from drydistill.eval_run import save

ROOT = Path("reports/query_compact/olmo2_decode_fusion")
PROFILE = ROOT/"hotspots.json"
PLAN = ROOT/"fusion_protocol.json"
OUTPUT = ROOT/"fusion.json"
ROLES = ("teacher","physical_eager_qk","physical_fused_qk")
ROUNDS = 6
PROJECTION_LAYERS = (0,15,31)


def compare(rows):
    rng = np.random.default_rng(20261219)
    draws = rng.integers(len(rows), size=(10_000,len(rows)))
    result = {}
    for field in rows[0][ROLES[-1]]:
        data = {role: np.array([x[role][field] for x in rows]) for role in ROLES}
        centers = {role: float(np.median(values)) for role,values in data.items()}
        effects = {}
        target = data[ROLES[-1]]
        for ref in ROLES[:-1]:
            x = data[ref]
            trial = 100*(np.median(target[draws],axis=1)/np.median(x[draws],axis=1)-1)
            effects[ref] = {"change_percent":100*(centers[ROLES[-1]]/centers[ref]-1),
                            "paired_95_percent":np.quantile(trial,(.025,.975)).tolist()}
        result[field] = {"medians":centers,"fused_vs":effects}
    return result


def bitwise(a,b):
    return a.dtype==b.dtype and a.shape==b.shape and a.view(torch.int16).equal(b.view(torch.int16))


def layer_input(model, decoder, prefix, token, position, scope):
    values = {}

    def attach(i):
        def capture(_projection, args):
            values[i] = args[0].detach().clone()
        return capture

    with scope():
        decoder.prefill([prefix],[0])
    with ExitStack() as clean:
        for i,layer in enumerate(model.model.layers):
            clean.callback(layer.self_attn.q_proj.register_forward_pre_hook(attach(i)).remove)
        decoder.forward(token,decoder.slots,position)
    if len(values)!=len(model.model.layers):
        raise ValueError("The original student failed to provide actual B1 projection inputs")
    return values


def projections(runtime, activations):
    observed = {}
    for i,pair in enumerate(runtime.pairs):
        hidden = activations[i]
        before = [fun(hidden) for fun in pair.forwards]
        after = (pair.q(hidden),pair.k(hidden))
        observed[i+1] = [{"projection":s,"bitwise":bitwise(a,b),"max_abs":float((a.float()-b.float()).abs().max())}
                         for s,a,b in zip(("q","k"),before,after,strict=True)]
    return observed


def forced(decoder, prefix, tokens, positions, scope):
    with scope():
        first = decoder.prefill([prefix],[0]).clone()
    observed = [first]
    for tok,pos in zip(tokens,positions,strict=True):
        decoder.replay(tok,pos)
        observed.append(decoder.logits.clone())
    return torch.cat(observed)


def free(decoder, prefix, positions, scope):
    with scope():
        ids = [decoder.prefill([prefix],[0]).argmax(-1)]
    for pos in positions[:-1]:
        decoder.replay(ids[-1][:,None],pos)
        ids.append(decoder.output.clone())
    return torch.cat(ids).tolist()


def isolated_pair(pair, hidden, device):
    def original():
        return pair.forwards[0](hidden),pair.forwards[1](hidden)

    def fused():
        return pair.q(hidden),pair.k(hidden)

    graphs = {}
    outputs = {}
    for role,fun in (("eager_qk",original),("fused_qk",fused)):
        graph = torch.cuda.CUDAGraph()
        side = torch.cuda.Stream(device=device)
        caller = torch.cuda.current_stream(device)
        side.wait_stream(caller)
        with torch.cuda.stream(side):
            for _ in range(3):
                fun()
        caller.wait_stream(side)
        with torch.cuda.graph(graph,stream=side):
            outputs[role] = fun()
        graphs[role] = graph
    for graph in graphs.values():
        graph.replay()
    torch.cuda.synchronize(device)
    if any(not bitwise(x,y) for x,y in zip(outputs["eager_qk"],outputs["fused_qk"],strict=True)):
        raise ValueError("The isolated replay produced different compact tensors")
    samples = []
    for i in range(9):
        observed = {}
        order = tuple(graphs) if i%2==0 else tuple(reversed(graphs))
        for name in order:
            start,end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
            start.record()
            for _ in range(32):
                graphs[name].replay()
            end.record()
            end.synchronize()
            observed[name] = start.elapsed_time(end)/32
        samples.append(observed)
    medians = {k:float(np.median([r[k] for r in samples])) for k in graphs}
    return {"samples_ms":samples,"medians_ms":medians,
            "change_percent": 100*(medians["fused_qk"]/medians["eager_qk"]-1)}


@torch.inference_mode()
def run(device):
    original,cohorts = freeze()
    profile = read(PROFILE)
    if "gpu_end" not in profile or any(not p["sampled_output_logits_bitwise"]
           for roles in profile["cases"].values() for p in roles.values()):
        raise ValueError("Use the completed bitwise-validated hotspot profile before choosing the intervention")
    lock = seal(PLAN, {
        "whole_graph_protocol_sha256":sha256(PRIOR),"profile_sha256":sha256(PROFILE),
        "files":{f:sha256(f) for f in (str(Path(__file__)),"src/drydistill/compact_decode_fusion.py")},
        "method":"One Triton launch restores both Q/K from their original separate BF16 GEMVs. "
                 "Original FP32 rank sum, individual diagonal dot, sqrt, BF16 casting and stock RMS normalization. "
                 "Static inverse maps and squared diagonal coefficients, one shared square of each hidden token.",
        "gate":"Both prefixes must reproduce all 64 layer Q/K output tensors on the real first B1 input, all 65 forced logits vectors bitwise and all 64 free output IDs. "
               "Only then run identical-prefix timing, including the optimized dense teacher.",
        "timing":"Six rotated paired rounds. Same fixed KV and prefill, same teacher and physical model checkpoints, same 64 corpus tokens. "
                 "Separate isolated Q/K captured loops have original projection inputs and omit subsequent normalization.",
        "physical_checkpoints":original["checkpoint_receipts"],"prefixes":original["fixed_prompt_and_suffix"],
    })
    torch.cuda.set_device(device)
    torch.use_deterministic_algorithms(True)
    teacher = checkpoint("teacher",device,original)
    model = checkpoint("physical",device,original)
    prefill = CompactPrefillRows(model).active
    teacher_dec = Olmo2Decoder(teacher)
    baseline = Olmo2Decoder(model)
    fusion = CompactDecodePairs(model)
    with fusion.active():
        optimized = Olmo2Decoder(model)
    print("captured three whole-step graphs",flush=True)
    arms = dict(zip(ROLES,((teacher_dec,nullcontext),(baseline,prefill),(optimized,prefill)),strict=True))
    result = {"protocol_sha256":sha256(PLAN),"gpu_start":gpu_snapshot(device),"cases":{},
              "additional_fusion_runtime_bytes":fusion.resident_extra_bytes,
              "parameters":{"teacher":sum(p.numel() for p in teacher.parameters()),
                            "both_physical_arms":sum(p.numel() for p in model.parameters())}}
    stored = {}
    for name,(prefix,suffix) in cohorts.items():
        tokens = torch.tensor(suffix,device=device).view(STEPS,1,1)
        positions = torch.arange(len(prefix),len(prefix)+STEPS,device=device,dtype=torch.int32).view(STEPS,1)
        active = layer_input(model,baseline,prefix,tokens[0],positions[0],prefill)
        micro = projections(fusion,active)
        a,b = [forced(arm,prefix,tokens,positions,prefill) for arm in (baseline,optimized)]
        matching = [bitwise(x,y) for x,y in zip(a,b,strict=True)]
        ids_a,ids_b = [free(arm,prefix,positions,prefill) for arm in (baseline,optimized)]
        admitted = (all(x["bitwise"] for group in micro.values() for x in group) and all(matching) and ids_a==ids_b)
        result["cases"][name] = {
            "exactness_pass":admitted,"projection_outputs":micro,
            "logit_positions_bitwise":matching,"max_logit_abs_delta":float((a.float()-b.float()).abs().max()),
            "baseline_free_ids":ids_a,"fused_free_ids":ids_b,
        }
        stored[name] = (prefix,tokens,positions,active)
        save(OUTPUT,result)
        print("exactness",name,admitted,sum(matching),sum(x==y for x,y in zip(ids_a,ids_b,strict=True)),
              float((a.float()-b.float()).abs().max()),flush=True)
    result["admitted"] = all(k["exactness_pass"] for k in result["cases"].values())
    if result["admitted"]:
        for name,(prefix,tokens,positions,active) in stored.items():
            rounds = []
            for i in range(-1,ROUNDS):
                offset = i%len(ROLES)
                order = ROLES[offset:]+ROLES[:offset]
                observed = {role:measure(*arms[role],prefix,tokens,positions) for role in order}
                if i>=0:
                    rounds.append(observed)
            case = result["cases"][name]
            case.update(rounds=rounds,timing=compare(rounds))
            case["isolated_pairs"] = {i+1:isolated_pair(fusion.pairs[i],active[i],device) for i in PROJECTION_LAYERS}
            print("speed",name,case["timing"],flush=True)
            save(OUTPUT,result)
    result["gpu_end"] = gpu_snapshot(device)
    save(OUTPUT,result)
    print("fused test complete",sha256(OUTPUT),flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--device",default="cuda:4")
    args = cli.parse_args()
    torch.set_num_threads(4)
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != WORKSPACE:
        raise ValueError("Use the fixed CUDA workspace configuration")
    run(torch.device(args.device))
