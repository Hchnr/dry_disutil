"""Isolate exactness, latency and CUDA dispatch for K output alignment on real FFN128 inputs."""

import argparse
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from bench_olmo_bpe_native import gpu_snapshot

from drydistill.compact_projection_prefill import CompactPrefillRows
from drydistill.olmo_decode import Decoder, decoder_layer_rope
from scripts import bench_fused_qk_ffn_compact_norm as decode
from scripts import bench_fused_qk_ffn_native as native
from scripts import confirm_fused_qk_ffn_prefill_rms as prior
from scripts.ifeval_run import sha, verify, write_json
from scripts.math_code_readiness import read_json

ROOT = prior.ROOT.parent / "math_delta_path_qk_ffn_k_alignment"
LOCK, OUT = ROOT / "protocol.json", ROOT / "result.json"
PRIOR_SHA = "6f4f2cee949b932cb70b98829f980408ac6eadc90f40a1b405a714672eb6ab0c"
ROLES = ("native", "mm_out", "pad16", "stride16")
CANDIDATES = ("pad16", "stride16")
ALIGNMENT, ROUNDS, INNER = 16, 8, 64


def freeze():
    parent, inputs, _, _ = prior.freeze()
    verify(prior.OUT, PRIOR_SHA)
    evidence = read_json(prior.OUT)
    if evidence["protocol_sha256"] != sha(prior.LOCK) or not all(
        c["precision_gate"] for c in evidence["diagnostic"].values()
    ):
        raise ValueError("Expected calibrated real compact prefill states from the prior experiment")
    lock = native.seal(LOCK, {
        "source_sha256": {str(p): sha(p) for p in (Path(__file__), prior.LOCK, prior.OUT)},
        "checkpoints": parent["checkpoints"], "diagnostic_cases": parent["diagnostic_cases"],
        "context_cache": parent["context_cache"], "layers_one_based": [1, 16, 32],
        "alignment": ALIGNMENT, "rounds": ROUNDS, "graph_replays_per_round": INNER, "arms": list(ROLES),
        "pad16": "K main GEMM weight gains zero rows to a multiple of 16. Compare logical output slice "
                 "without a contiguous copy, compatible with a downstream kernel aware of row stride.",
        "stride16": "Keep weight and exact logical GEMM sizes. Allocate row-aligned output backing, call mm.out "
                    "on its noncontiguous logical view, and audit that storage was not replaced.",
        "control": "Native original BF16 F.linear and API-matched contiguous mm.out. Record CPU dispatch "
                   "and CUDA kernels for layer 16 Q and all K modes on both real inputs.",
        "admission": "All six raw BF16 logical output tensors bitwise match; each of six paired medians faster "
                     "than native; both cohort aggregate paired 95% upper endpoints below zero. Candidates "
                     "are considered in order pad16, stride16. No end-to-end graph if no candidate qualifies.",
    })
    return lock, inputs


def operators(hidden, weight):
    length, width = hidden.shape[1], weight.shape[0]
    aligned = (width + ALIGNMENT - 1) // ALIGNMENT * ALIGNMENT
    flat = hidden.reshape(length, hidden.shape[-1])
    transposed = weight.T
    padded = F.pad(weight, (0, 0, 0, aligned - width))
    contiguous = hidden.new_empty((length, width))
    backing = hidden.new_empty((length, aligned))
    logical = backing[:, :width]

    def native_gemm():
        return F.linear(hidden, weight)

    def pad_gemm():
        return F.linear(hidden, padded)[..., :width]

    def mm_out():
        return torch.mm(flat, transposed, out=contiguous).unsqueeze(0)

    def stride_gemm():
        return torch.mm(flat, transposed, out=logical).unsqueeze(0)

    return {
        "native": native_gemm, "mm_out": mm_out, "pad16": pad_gemm, "stride16": stride_gemm,
    }, logical, padded.shape[0]


def compare(a, b):
    if a.shape != b.shape or a.dtype != torch.bfloat16 or b.dtype != torch.bfloat16:
        raise ValueError("Expected matched raw BF16 logical projection shape")
    different = int((a.view(torch.int16) != b.view(torch.int16)).sum())
    delta = a.float() - b.float()
    return {"bitwise": not different, "different_values": different, "elements": a.numel(),
            "absolute_max": float(delta.abs().max()), "relative_l2": float(delta.norm() / a.float().norm())}


def profile_one(operation, device):
    try:
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                 torch.profiler.ProfilerActivity.CUDA], record_shapes=True) as trace:
            operation()
            torch.cuda.synchronize(device)
        gpu = [event.name for event in trace.events() if str(event.device_type).endswith("CUDA")]
        cpu = [event.name for event in trace.events() if event.name.startswith("aten::")]
        return {"cuda_kernels": gpu, "selected_aten_operators": cpu}
    except RuntimeError as error:
        return {"profile_error": str(error)}


def statistics(times):
    rng = np.random.default_rng(20261219)
    idx = rng.integers(len(times), size=(10_000, len(times)))
    vals = {role: np.array([row[role] for row in times]) for role in ROLES}
    mid = {role: float(np.median(values)) for role, values in vals.items()}
    effects = {}
    for role, ref in (("mm_out","native"), ("pad16","native"), ("stride16","native"), ("stride16","mm_out")):
        z = 100 * (np.median(vals[role][idx], axis=1) / np.median(vals[ref][idx], axis=1) - 1)
        effects[f"{role}_vs_{ref}"] = {"change_percent": 100 * (mid[role] / mid[ref] - 1),
                                       "paired_95_percent": np.quantile(z,[.025,.975]).tolist()}
    return {"median_us": mid, "contrasts": effects}


def aligned_layer(hidden, attention, layer):
    device = hidden.device
    weight = attention.k_proj.weight[:-1]
    ops, outview, width = operators(hidden, weight)
    outputs, graphs = {}, {}
    current = torch.cuda.current_stream(device)
    for role, fn in ops.items():
        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(current)
        with torch.cuda.stream(stream):
            for _ in range(3):
                fn()
        current.wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            outputs[role] = fn()
        graphs[role] = graph
    for graph in graphs.values():
        graph.replay()
    torch.cuda.synchronize(device)
    if outputs["stride16"].data_ptr() != outview.data_ptr() or outputs["stride16"].stride(-2) != width:
        raise ValueError("Stride-only GEMM did not preserve its requested destination")
    if outputs["pad16"].stride(-2) != width:
        raise ValueError("Padded logical view did not preserve its aligned row stride")
    parity = {key: compare(outputs["native"], value) for key, value in outputs.items() if key != "native"}

    times = []
    for i in range(ROUNDS):
        phase = (i + layer) % len(ROLES)
        values = {}
        for role in ROLES[phase:] + ROLES[:phase]:
            a, b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            a.record()
            for _ in range(INNER):
                graphs[role].replay()
            b.record()
            b.synchronize()
            values[role] = a.elapsed_time(b) * 1000 / INNER
        times.append(values)
    result = {"layer": layer, "tokens": hidden.shape[1], "k_logical_width": weight.shape[0],
              "q_logical_width": attention.q_proj.weight.shape[0] - 1, "k_aligned_width": width,
              "row_strides": {key: value.stride(-2) for key, value in outputs.items()},
              "parity": parity, "raw_us": times, "timing": statistics(times)}
    if layer == 16:
        result["dispatch"] = {role: profile_one(fn, device) for role, fn in ops.items()}
        result["dispatch"]["q_native"] = profile_one(lambda: F.linear(hidden, attention.q_proj.weight[:-1]), device)
    return result


def cohort_summary(layers):
    timings = [{r: sum(layer["raw_us"][i][r] for layer in layers) for r in ROLES} for i in range(ROUNDS)]
    return statistics(timings)


@torch.inference_mode()
def run(device):
    if OUT.exists():
        raise FileExistsError(OUT)
    lock, inputs = freeze()
    torch.cuda.set_device(device)
    torch.use_deterministic_algorithms(True)
    result = {"protocol_sha256": sha(LOCK), "gpu_start": gpu_snapshot(device), "cases": {}}
    model = decode.verified_model(lock, "ffn128", device)
    with decoder_layer_rope():
        decoder = Decoder(model, batch=1, context=lock["context_cache"], graph=False)
    old = CompactPrefillRows(model)
    for name, (prefix, _) in inputs.items():
        captured = prior.sampled_prefills(model, decoder, old.active, prefix)
        layers = []
        for i, hidden in captured.items():
            measured = aligned_layer(hidden, model.model.layers[i].self_attn, i + 1)
            layers.append(measured)
            print("raw BF16", name, i+1, {r: x["different_values"] for r,x in measured["parity"].items()}, flush=True)
        result["cases"][name] = {"layers": layers, "aggregate": cohort_summary(layers)}
        write_json(OUT, result)
    checks = {}
    for role in CANDIDATES:
        comparison = f"{role}_vs_native"
        cases = result["cases"].values()
        exact = all(layer["parity"][role]["bitwise"] for item in cases for layer in item["layers"])
        both_upper = all(item["aggregate"]["contrasts"][comparison]["paired_95_percent"][1] < 0 for item in cases)
        all_negative = all(layer["timing"]["contrasts"][comparison]["change_percent"] < 0
                           for item in cases for layer in item["layers"])
        checks[role] = {"all_exact": exact, "both_aggregate_uppers_below_zero": both_upper,
                        "all_six_medians_faster": all_negative, "admitted": exact and both_upper and all_negative}
    result["admission"] = checks
    result["selected"] = next((r for r in CANDIDATES if checks[r]["admitted"]), None)
    result["gpu_final"] = gpu_snapshot(device)
    write_json(OUT, result)
    print("complete", sha(OUT), checks, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "run"))
    parser.add_argument("--device", default="cuda:3")
    arg = parser.parse_args()
    torch.set_num_threads(4)
    if arg.stage == "freeze":
        freeze()
        print(sha(LOCK))
    elif os.environ.get("CUBLAS_WORKSPACE_CONFIG") == ":4096:8":
        run(torch.device(arg.device))
    else:
        raise ValueError("Use the established deterministic workspace")
