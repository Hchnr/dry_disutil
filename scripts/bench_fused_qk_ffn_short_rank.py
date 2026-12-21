"""Measure native paired rank-8 repair reduction on the fixed OLMo 3 FFN128 student."""

import argparse
import os
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from bench_olmo2_decode_fusion import bitwise, layer_input
from bench_olmo_bpe_native import gpu_snapshot

from drydistill.compact_olmo3_decode_norm import CompactOlmo3DecodeNormPairs, CompactOlmo3Decoder
from drydistill.compact_olmo3_energy import CompactOlmo3EnergyPairs
from drydistill.compact_olmo3_short_rank import CompactOlmo3ShortRankPairs
from drydistill.compact_projection_prefill import CompactPrefillRows
from scripts import bench_fused_qk_ffn_compact_norm as decode
from scripts import bench_fused_qk_ffn_energy as energy
from scripts import bench_fused_qk_ffn_native as native
from scripts import confirm_fused_qk_ffn_prefill_norm as combo
from scripts.ifeval_run import sha, verify, write_json
from scripts.math_code_readiness import read_json

FOLDER = energy.FOLDER.parent / "math_delta_path_qk_ffn_short_rank"
LOCK, OUT = FOLDER / "protocol.json", FOLDER / "result.json"
PRIOR_SHA = "01330df94eac0b9c1131c60cba488beb9761641d25c963c2c6dd38940d81b18e"
ROLES = ("dense", "prefill_decode", "fused_energy", "paired_rank")
ROUNDS = 8
LOCAL_LAYERS = (0, 15, 31)
TIMING_FIELDS = ("first_token_ms", "first_token_cuda_ms", "decode_wall_ms_per_step",
                 "decode_cuda_ms_per_step", "request_ms", "request_cuda_ms")


def freeze():
    parent, samples, _ = energy.freeze()
    verify(energy.OUT, PRIOR_SHA)
    prior = read_json(energy.OUT)
    if prior["protocol_sha256"] != sha(energy.LOCK) or not prior["precision_gate"]:
        raise ValueError("Expected the sealed exact scalar energy comparison")
    files = [Path(__file__), energy.LOCK, energy.OUT, Path("src/drydistill/compact_olmo3_short_rank.py")]
    lock = native.seal(LOCK, {
        "sources": {str(file): sha(file) for file in files},
        "cases": parent["cases"],
        "checkpoints": parent["checkpoints"],
        "context_cache": parent["context_cache"],
        "decode_steps": parent["decode_steps"],
        "batch": parent["batch"],
        "roles": list(ROLES),
        "rounds": ROUNDS,
        "change": "Fuse FP32 squaring of the hidden input and the two BF16 rank-8 tails. Sum just those "
                  "two short contiguous rows in one native Torch reduction. Keep separate BF16 GEMVs, "
                  "separate FP32 diagonal dot products and 4096-coordinate RMS reductions, and the prior "
                  "precise sqrt plus BF16 energy slot and normalization kernels.",
        "gate": "Before graph capture, compare actual per-layer hidden squares and both rank sums bitwise "
                "in FP32, and both normalized Q/K tensors in BF16, on the first real decode token for both "
                "prefixes. Then require exact 65-position full-vocabulary BF16 logits and 64 free IDs per "
                "prefix, including the archived digest from the previous exact implementation.",
        "isolated": {"layer_indices_zero_based": list(LOCAL_LAYERS), "rotations": 8, "graph_replays": 64,
                     "scope": "Pair of complete Q/K normalization operators on the saved same hidden states. "
                              "Local comparison against scalar energy fusion only after the whole-graph exact gate."},
        "timing": "Four rotated same-device whole-step graphs, keep all resident under one lease. All students "
                  "share the same physical weights and optimized prefill. Fixed 64-token same-document continuation, "
                  "one warm round and eight timed rounds, paired round bootstrap of median ratios.",
        "near_dense_request_upper_percent": 5.0,
    })
    return lock, samples, prior


def exact_fp32(a, b):
    return a.dtype == b.dtype == torch.float32 and a.shape == b.shape and a.view(torch.int32).equal(b.view(torch.int32))


def local_gate(model, decoder, old, candidate, prompt, suffix, scope):
    token = torch.tensor([[suffix[0]]], device=decoder.device)
    pos = torch.tensor([len(prompt)], device=decoder.device, dtype=torch.int32)
    states = layer_input(model, decoder, prompt, token, pos, scope)
    layers = []
    for i, (original, paired) in enumerate(zip(old.pairs, candidate.pairs, strict=True)):
        hidden = states[i]
        thin = tuple(F.linear(hidden, w) for w in original.weights)
        expected_square = hidden.float().square()
        expected_rank = [val[..., n:].float().square().sum(-1) for val, n in zip(thin, original.active, strict=True)]
        square, rank = paired.short_terms(hidden, thin)
        normalized = [bitwise(a, b) for a, b in zip(original.normalized(hidden), paired.normalized(hidden), strict=True)]
        ranks = [exact_fp32(a, b) for a, b in zip(expected_rank, rank, strict=True)]
        layers.append({"layer": i + 1, "hidden_square_exact": exact_fp32(expected_square, square),
                       "rank_exact": ranks, "normalized_qk_exact": normalized,
                       "rank_expected_fp32_bits": [int(a.view(torch.int32).item()) for a in expected_rank],
                       "rank_candidate_fp32_bits": [int(a.view(torch.int32).item()) for a in rank]})
    return layers, states


def estimate(trials, fields, roles):
    rng = np.random.default_rng(20261219)
    idx = rng.integers(len(trials), size=(10_000, len(trials)))
    result = {}
    for field in fields:
        values = {r: np.array([round_[r][field] for round_ in trials]) for r in roles}
        mid = {r: float(np.median(v)) for r, v in values.items()}
        effects = {}
        for base in roles[:-1]:
            sampled = 100 * (np.median(values[roles[-1]][idx], axis=1) /
                             np.median(values[base][idx], axis=1) - 1)
            effects[base] = {"change_percent": 100 * (mid[roles[-1]] / mid[base] - 1),
                             "paired_95_percent": np.quantile(sampled, [.025, .975]).tolist()}
        result[field] = {"median": mid, "paired_vs": effects}
    return result


def isolated(previous, proposed, hidden, device):
    work = {"fused_energy": previous.normalized, "paired_rank": proposed.normalized}
    outputs, graphs = {}, {}
    current = torch.cuda.current_stream(device)
    for role, operation in work.items():
        capture = torch.cuda.Stream(device=device)
        capture.wait_stream(current)
        with torch.cuda.stream(capture):
            for _ in range(3):
                operation(hidden)
        current.wait_stream(capture)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=capture):
            outputs[role] = operation(hidden)
        graphs[role] = graph
    for graph in graphs.values():
        graph.replay()
    torch.cuda.synchronize(device)
    if not all(bitwise(x, y) for x, y in zip(*outputs.values(), strict=True)):
        raise ValueError("The isolated capture differs after the exact gate")
    trials = []
    for i in range(8):
        order = list(work) if i % 2 == 0 else list(reversed(work))
        row = {}
        for role in order:
            begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            begin.record()
            for _ in range(64):
                graphs[role].replay()
            end.record()
            end.synchronize()
            row[role] = {"microseconds": begin.elapsed_time(end) * 1000 / 64}
        trials.append(row)
    return {"rounds": trials, "summary": estimate(trials, ("microseconds",), tuple(work))}


@torch.inference_mode()
def run(device):
    if OUT.exists():
        raise FileExistsError(OUT)
    lock, cases, prior = freeze()
    torch.cuda.set_device(device)
    torch.use_deterministic_algorithms(True)
    if torch.cuda.mem_get_info(device)[0] < 30 * 1024**3:
        raise RuntimeError("Need at least 30 GiB for two models and four graphs")
    output = {"protocol_sha256": sha(LOCK), "gpu_start": gpu_snapshot(device), "round_orders": [], "cases": {}}
    model = decode.verified_model(lock, "ffn128", device)
    prefill = CompactPrefillRows(model)
    scalar = CompactOlmo3EnergyPairs(model)
    candidate = CompactOlmo3ShortRankPairs(model)
    ctx = lock["context_cache"]
    scalar_student = CompactOlmo3Decoder(model, ctx, runtime=scalar)
    activations = {}
    for name, (prefix, suffix) in cases.items():
        local, activations[name] = local_gate(model, scalar_student, scalar, candidate, prefix, suffix, prefill.active)
        passed = all(row["hidden_square_exact"] and all(row["rank_exact"])
                     and all(row["normalized_qk_exact"]) for row in local)
        output["cases"][name] = {"local": local, "local_gate": passed, "raw_rounds": []}
        print("local precision", name, passed, sum(sum(row["rank_exact"]) for row in local), flush=True)
        write_json(OUT, output)
    if not all(case["local_gate"] for case in output["cases"].values()):
        output.update(precision_gate=False, stopped_at="local_fp32_and_qk", gpu_final=gpu_snapshot(device))
        write_json(OUT, output)
        return

    paired_student = CompactOlmo3Decoder(model, ctx, runtime=candidate)
    for name, (prefix, suffix) in cases.items():
        old = combo.write_checks(scalar_student, prefix, suffix, prefill.active)
        new = combo.write_checks(paired_student, prefix, suffix, prefill.active)
        evidence = combo.compare(old, new)
        archived = prior["cases"][name]["audit"]
        matches = evidence["a_logits_sha256"] == archived["b_logits_sha256"] and evidence["free_a"] == archived["free_b"]
        exact = evidence["exact"] and matches
        output["cases"][name].update(graph=evidence, matches_archive=matches, precision_gate=exact)
        print("graph precision", name, sum(evidence["position_bitwise"]), matches, exact, flush=True)
        write_json(OUT, output)
    output["precision_gate"] = all(case["precision_gate"] for case in output["cases"].values())
    if not output["precision_gate"]:
        output.update(stopped_at="whole_graph", gpu_final=gpu_snapshot(device))
        write_json(OUT, output)
        return

    for name, states in activations.items():
        output["cases"][name]["isolated"] = {
            str(i + 1): isolated(scalar.pairs[i], candidate.pairs[i], states[i], device) for i in LOCAL_LAYERS
        }
    print("isolated timings complete", flush=True)
    write_json(OUT, output)

    previous = CompactOlmo3Decoder(model, ctx, runtime=CompactOlmo3DecodeNormPairs(model))
    torch.cuda.empty_cache()
    if torch.cuda.mem_get_info(device)[0] < 15 * 1024**3:
        raise RuntimeError("The shared occupancy grew before dense placement")
    dense_model = decode.verified_model(lock, "dense", device)
    dense = CompactOlmo3Decoder(dense_model, ctx)
    arms = {"dense": (dense, nullcontext), "prefill_decode": (previous, prefill.active),
            "fused_energy": (scalar_student, prefill.active), "paired_rank": (paired_student, prefill.active)}
    for i in range(-1, ROUNDS):
        offset = i % len(ROLES)
        order = ROLES[offset:] + ROLES[:offset]
        if i >= 0:
            output["round_orders"].append(list(order))
        for name, (prefix, suffix) in cases.items():
            times = {}
            for role in order:
                graph, scope = arms[role]
                with scope():
                    times[role] = native.measure(graph, prefix, suffix)
            if i >= 0:
                output["cases"][name]["raw_rounds"].append(times)
        if i >= 0:
            print("round", i + 1, {n: {r: round(m["request_ms"], 2) for r, m in c["raw_rounds"][-1].items()}
                                    for n, c in output["cases"].items()}, flush=True)
            write_json(OUT, output)
    for case in output["cases"].values():
        case["timing"] = estimate(case["raw_rounds"], TIMING_FIELDS, ROLES)
    output["gpu_final"] = gpu_snapshot(device)
    write_json(OUT, output)
    print("complete", sha(OUT), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "run"))
    parser.add_argument("--device", default="cuda:3")
    args = parser.parse_args()
    torch.set_num_threads(4)
    if args.stage == "freeze":
        freeze()
        print(sha(LOCK))
    elif os.environ.get("CUBLAS_WORKSPACE_CONFIG") == ":4096:8":
        run(torch.device(args.device))
    else:
        raise ValueError("Use the established deterministic CUDA workspace")
