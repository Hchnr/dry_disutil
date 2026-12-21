"""Trace the signed student and replace only its two native-order decode RMS means."""

import argparse
import fcntl
import itertools
import random
from collections import defaultdict
from contextlib import ExitStack
from functools import partial
from pathlib import Path
from statistics import median
from unittest.mock import patch

import bench_olmo_b2_prefill_rotary_signed_zero as previous
import numpy as np
import torch
import torch.nn.functional as F

from drydistill.eval_data import sha256
from drydistill.eval_run import save
from drydistill.olmo3_b2_decode_native_mean import CompactOlmo3B2DecodeNativeMean
from drydistill.olmo3_b2_prefill_rotary_restore import CompactOlmo3PrefillRotaryPairs
from drydistill.olmo3_b2_prefill_rotary_signed_zero import use_signed_rotary_restore
from drydistill.olmo3_b2_rms_scalar_write import _energy_and_squares
from drydistill.olmo_rope import olmo_layer_rope
from drydistill.qwen_vocab_subspace_runtime import without_eos

base = previous.first
matched, long, anchor = base.matched, base.long, base.anchor
ROOT = previous.ROOT / "decode_native_order_mean"
LOCK = ROOT / "protocol.json"
GPU = 5
SEED = 202612192045
LAYERS = (0, 15, 31)
TOKEN_STEPS = (0, 15, 30)


def freeze():
    prior = previous.freeze()
    torch_reduce = Path(torch.__file__).parent / "include/ATen/native/cuda/Reduce.cuh"
    files = (Path(__file__), previous.LOCK, torch_reduce,
             previous.ROOT / "pg19_gpu5/result.json", Path("src/drydistill/olmo3_b2_decode_native_mean.py"))
    real = [{"kind": "real", "order": list(p + p[::-1])} for p in itertools.permutations(matched.ARMS)] * 3
    sham = [{"kind": "sham", "order": list(p)} for p in ("ABBA", "BAAB")] * 4
    rounds = real + sham
    random.Random(SEED).shuffle(rounds)
    local = ["ABBA", "BAAB"] * 8
    random.Random(SEED + 1).shuffle(local)
    plan = prior | {"source_sha256": prior["source_sha256"] | {str(p): sha256(p) for p in files},
                    "runtime": "Keep signed fused prefill, both BF16 decode GEMMs, the native rank and "
                               "diagonal FP32 operations, final normalized write and full request delivery. "
                               "For (2,1,4096) decode only, compute the original 256-lane vectorized mean "
                               "order on each side/row, using one paired launch and no FP32 square buffer.",
                    "assigned_device": GPU, "cohort": "pg19", "probe_layers": list(LAYERS),
                    "probe_steps_zero_based": list(TOKEN_STEPS), "local_orders": local, "local_replays": 8,
                    "warmup": real[:2], "rounds": rounds, "bootstrap_seed": SEED,
                    "scope": "First profile the actual uninstrumented native teacher and signed-student graphs "
                             "by TTFT and the complete 31-step replay. Compare the original and replacement "
                             "Q/K region on matched real states, independent of request timing. "
                             "Require original carriers, FP32 means, final BF16 Q/K and all request logits, "
                             "IDs, and active KV bytes. Local same-stream graph timing is permitted under "
                             "shared load and does not establish end-to-end speed. Full timing preserves "
                             "the inherited held-lease low-interference gate."}
    if LOCK.exists():
        if long.current.prior.read(LOCK) != plan:
            raise ValueError("The native B2 mean protocol changed")
    else:
        ROOT.mkdir(parents=True, exist_ok=True)
        save(LOCK, plan)
    return plan


def trace_nodes(action, device):
    with torch.profiler.profile(activities=(torch.profiler.ProfilerActivity.CPU,
                                           torch.profiler.ProfilerActivity.CUDA)) as profile:
        result = action()
        torch.cuda.synchronize(device)
    grouped = defaultdict(lambda: {"count": 0, "kernel_us": 0.0})
    for event in profile.events():
        if event.device_type != torch.autograd.DeviceType.CUDA:
            continue
        entry = grouped[event.name]
        entry["count"] += 1
        entry["kernel_us"] += event.time_range.elapsed_us()
    if not grouped:
        raise ValueError("The CUDA profile did not record any actual graph nodes")
    return result, dict(grouped)


def full_request_nodes(graph, cpu, suffix):
    device = graph.model.device

    def deliver_first():
        prefill = graph.prefill(cpu)
        first = without_eos(prefill.logits, graph.model.config.eos_token_id)
        return prefill, first, first.flatten().tolist()

    (prefill, first, ids), prefill_nodes = trace_nodes(deliver_first, device)

    def deliver_tail():
        _, produced = graph.decode.replay(prefill, first, suffix)
        return produced.flatten().tolist()

    tail, tail_nodes = trace_nodes(deliver_tail, device)
    return {"ids": ids + tail, "prefill": prefill_nodes, "continuation": tail_nodes}


def native_means(pair, hidden, thin, ranks, diagonals):
    energy = tuple(hidden.new_empty((2, 1)) for _ in thin)
    squares = tuple(torch.empty_like(hidden, dtype=torch.float32) for _ in thin)
    _energy_and_squares[(2, 16)](
        *thin, *pair.inverse, *ranks, *diagonals, *energy, *squares, *(t.shape[-1] for t in thin),
        *pair.slots, 4096, 512, enable_fp_fusion=False,
    )
    return energy, tuple(s.mean(-1, keepdim=True) for s in squares)


def scalar_proof(a, b, hidden):
    thin = tuple(F.linear(hidden, w) for w in a.weights)
    square, ranks = a.short_terms(hidden, thin, tuple(t.shape[-1] for t in thin))
    diagonals = tuple(square @ d for d in a.diagonal)
    u, v = native_means(a, hidden, thin, ranks, diagonals)
    x, y = b.mean_and_carrier(hidden, thin, ranks, diagonals)
    return {"carrier": [matched.bitwise(p,q) for p,q in zip(u,x,strict=True)],
            "fp32_mean": [int((p.view(torch.int32) != q.view(torch.int32)).count_nonzero())
                          for p,q in zip(v,y,strict=True)],
            "bf16_projection": [matched.bitwise(p,q) for p,q in zip(a.normalized(hidden), b.normalized(hidden),
                                                                     strict=True)]}


def collect(student, runtime, cpu, suffix):
    inputs = {}
    step = -1
    mask = {"full_attention": None, "sliding_attention": None}

    def hook(i):
        def save_input(_module, args):
            if step in TOKEN_STEPS:
                inputs[step, i] = args[0].detach().clone()
        return save_input

    with ExitStack() as ctx:
        ctx.enter_context(runtime.active())
        for i in LAYERS:
            ctx.callback(student.model.model.layers[i].self_attn.q_proj.register_forward_pre_hook(hook(i)).remove)
        ids = long.old.prior.common.upload(cpu, student.model.device)
        out = student.model(input_ids=ids, use_cache=True, logits_to_keep=1)
        for step, next_ids in enumerate(suffix):
            out = student.model(input_ids=next_ids, past_key_values=out.past_key_values, attention_mask=mask,
                                use_cache=True, logits_to_keep=1)
    if set(inputs) != set(itertools.product(TOKEN_STEPS, LAYERS)):
        raise ValueError("The matched real prefill/decode did not publish the expected layer inputs")
    return inputs


def capture(action, device):
    side = torch.cuda.Stream(device=device)
    caller = torch.cuda.current_stream(device)
    side.wait_stream(caller)
    with torch.cuda.stream(side):
        _ = action()
    caller.wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=side):
        outputs = action()
    graph.replay()
    torch.cuda.synchronize(device)
    return graph, outputs


def sample_local(graphs, plan):
    records = []
    for order in plan["local_orders"]:
        samples = {"A": [], "B": []}
        for name in order:
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record()
            for _ in range(plan["local_replays"]):
                graphs[name].replay()
            b.record()
            b.synchronize()
            samples[name].append(1000 * a.elapsed_time(b) / plan["local_replays"])
        records.append({"order": order, "samples_us": samples})
    delta = np.array([100*(np.mean(r["samples_us"]["B"])/np.mean(r["samples_us"]["A"]) - 1) for r in records])
    rng = np.random.default_rng(plan["bootstrap_seed"])
    draws = rng.integers(len(delta), size=(plan["bootstrap_replicates"], len(delta)))
    return {"records": records, "paired_median_delta_percent": float(median(delta)),
            "paired_ci95_percent": np.quantile(np.median(delta[draws], axis=1), [.025, .975]).tolist()}


@torch.inference_mode()
def run(plan):
    old, current = long.old, long.current
    lease = Path(f"/tmp/dry_disutil_20261218/cuda{GPU}.lease")
    with lease.open("r+") as fd, patch.object(old, "GPU", GPU):
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        output = ROOT / "pg19_gpu5"
        output.mkdir(exist_ok=False)
        with patch.object(old, "LOCK", LOCK):
            readiness = old.readiness(output / "readiness.json", plan["readiness"])
        if readiness["minimum_free_mib"] < plan["readiness"]["minimum_free_mib"]:
            raise RuntimeError("Insufficient H100 capacity for the paired request graphs")
        old.validate(old.freeze())
        device = torch.device(f"cuda:{GPU}")
        torch.cuda.set_device(device)
        torch.use_deterministic_algorithms(True)
        case = plan["cases"]["pg19"]
        cpu, suffix = current.tensor_inputs(case, 2, device)
        mirror = cpu.flip(0).contiguous().pin_memory()
        teacher = current.Weight("teacher", plan["models"]["teacher"], device)
        name = old.ROLES[1]
        student = current.Weight(name, plan["models"][name], device)
        result = {"protocol_sha256": sha256(LOCK), "readiness_qualified": readiness["eligible"]}
        path = output / "result.json"
        with ExitStack() as ctx, use_signed_rotary_restore():
            ctx.enter_context(olmo_layer_rope(teacher.model))
            ctx.enter_context(olmo_layer_rope(student.model))
            graphs = {"teacher": anchor.HandoffGraph(teacher, cpu, mirror, plan["policy"], attached=True)}
            with patch.object(anchor, "CompactOlmo3B2Pairs", CompactOlmo3PrefillRotaryPairs):
                graphs["original"] = anchor.HandoffGraph(student, cpu, mirror, plan["policy"], attached=True)
            traces = {r: full_request_nodes(g, cpu, suffix) for r,g in graphs.items()}
            save(output / "actual_graph_nodes.json", traces)
            result["actual_graph_nodes_sha256"] = sha256(output / "actual_graph_nodes.json")
            save(path, result)
            print("actual request node counts", {r: {p: sum(k["count"] for k in v[p].values())
                                                     for p in ("prefill", "continuation")} for r,v in traces.items()},
                  flush=True)
            previous_reference = long.current.prior.read(previous.ROOT / "pg19_gpu5/result.json")["proof"]
            for r in traces:
                previous_role = "teacher" if r == "teacher" else "grouped"
                if traces[r]["ids"] != previous_reference[previous_role]["forced"]["old_ids"]:
                    raise ValueError("Profiling changed the already archived forced IDs")
            runtime = CompactOlmo3B2DecodeNativeMean(student.model)
            old_pairs = graphs["original"].compact
            inputs = collect(student, old_pairs, cpu, suffix)
            proof = {}
            for (at, i), hidden in inputs.items():
                proof[f"{at + 1}/{i + 1}"] = scalar_proof(old_pairs.pairs[i], runtime.pairs[i], hidden)
            result["local_proof"] = proof
            passed = all(not any(values) for bits in proof.values() for values in bits.values())
            result["local_bit_gate"] = passed
            save(path, result)
            print("real decode bitwise", passed, proof, flush=True)
            if not passed:
                return
            local = {}
            with long.process_samples(GPU, output / "local_processes.jsonl"):
                for i in LAYERS:
                    hidden = inputs[15, i]
                    a, b = old_pairs.pairs[i], runtime.pairs[i]
                    g_a, y_a = capture(partial(a.normalized, hidden), device)
                    g_b, y_b = capture(partial(b.normalized, hidden), device)
                    if any(matched.bitwise(x,y) for x,y in zip(y_a,y_b,strict=True)):
                        raise ValueError("Same-input captured decode Q/K changed compared to eager")
                    _, nodes_a = trace_nodes(g_a.replay, device)
                    _, nodes_b = trace_nodes(g_b.replay, device)
                    local[i+1] = sample_local({"A": g_a, "B": g_b}, plan) | {"original_nodes": nodes_a,
                                                                            "candidate_nodes": nodes_b}
            result["real_local_timing"] = local
            save(path, result)
            print("local paired", {i: (x["paired_median_delta_percent"], x["paired_ci95_percent"])
                                   for i,x in local.items()}, flush=True)
            with patch.object(anchor, "CompactOlmo3B2Pairs", CompactOlmo3B2DecodeNativeMean):
                graphs["grouped"] = anchor.HandoffGraph(student, cpu, mirror, plan["policy"], attached=True)
            passed, exact = matched.proof(graphs, cpu, suffix, case["length"])
            result.update(bitwise_gate=passed, proof=exact, capture={k: g.creation for k,g in graphs.items()})
            save(path, result)
            print("complete request exact", passed, flush=True)
            if passed and readiness["eligible"]:
                with long.process_samples(GPU, output / "request_processes.jsonl"):
                    result["timing"] = matched.measure(plan, graphs, exact, cpu, suffix, output, GPU)
                save(path, result)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("freeze", "run"))
    args = cli.parse_args()
    protocol = freeze()
    print("protocol", sha256(LOCK), flush=True)
    if args.action == "run":
        run(protocol)
