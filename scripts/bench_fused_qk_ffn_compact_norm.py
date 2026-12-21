"""Measure the exact compact OLMo 3 FFN128 one-token projection/normalization path."""

import argparse
import os
from contextlib import nullcontext
from pathlib import Path

import torch
from bench_fused_qk_ffn_native import FOLDER as NATIVE
from bench_fused_qk_ffn_native import PATHS, RECEIPTS, freeze as reference_protocol, measure, seal
from bench_olmo_bpe_native import gpu_snapshot
from bench_olmo2_decode_fusion import bitwise, forced, free, layer_input
from bench_olmo2_decode_norm import normalized_probe
from compression_nll import load_checkpoint

from drydistill.compact_olmo3_decode_norm import CompactOlmo3DecodeNormPairs, CompactOlmo3Decoder
from scripts import bench_fused_qk_ffn_native as original
from scripts.confirm_olmo2_decode_norm import byte_sha
from scripts.ifeval_run import sha, verify, write_json

FOLDER = NATIVE.parent / "math_delta_path_qk_ffn_compact_norm"
LOCK = FOLDER / "protocol.json"
OUT = FOLDER / "result.json"
ROLES = ("dense", "ffn128", "ffn128_native_reductions")
ROUNDS, WARMUP_ROUNDS = 9, 1


def protocol():
    base, cases = reference_protocol()
    used = ["dense", "ffn128"]
    sources = [
        Path(__file__),
        Path("src/drydistill/compact_olmo3_decode_norm.py"),
        Path("src/drydistill/compact_decode_norm.py"),
        Path("src/drydistill/compact_decode_fusion.py"),
        Path("scripts/bench_olmo2_decode_norm.py"),
        Path("scripts/bench_olmo2_decode_fusion.py"),
        NATIVE / "protocol.json",
    ]
    record = seal(LOCK, {
        "source_sha256": {str(path): sha(path) for path in sources},
        "checkpoints": {role: base["roles"][role] for role in used},
        "cases": base["prefixes"],
        "context_cache": base["cache"],
        "batch": 1,
        "decode_steps": base["decode_steps"],
        "rounds": ROUNDS,
        "warmup_rounds": WARMUP_ROUNDS,
        "roles": list(ROLES),
        "runtime": "For both students use identical physical FFN128 weights, native prefill and layered RoPE. "
                   "During the candidate's whole one-token CUDA graph, keep PyTorch Q/K GEMVs, original FP32 "
                   "RMS repair reductions and BF16 energy store. Fuse paired restored squares and paired gain "
                   "writeback around the native per-projection FP32 mean/rsqrt into two Triton launches.",
        "gate": "Exact BF16 at the first real continuation after Q/K RMSNorm in every layer on both inputs; "
                "all full-vocabulary BF16 logits bitwise equal at prefill and 64 forced positions; "
                "all 64 free greedy IDs per case equal. Only the same-weight student pair must match.",
        "timing": "Nine balanced paired rounds, C4 384 and PG-19 768 source-token prefixes. Keep all three full "
                  "decode graphs resident with the two models. Each request uses native prefill and feeds the "
                  "same 64 real continuation IDs using the original synchronous Decoder.step API.",
        "statistics": "Paired 95% intervals over 10,000 round resamples; +5 percent is the previously used "
                      "upper bound for calling the wall-clock full request near dense.",
    })
    return record, cases


def verified_model(lock, role, device):
    record = lock["checkpoints"][role]
    path = PATHS[role]
    verify(RECEIPTS[role], record["receipt_sha256"])
    verify(path / "config.json", record["config_sha256"])
    for file, digest in record["shards"].items():
        verify(path / file, digest)
    model = load_checkpoint(path, "cpu")
    if model.dtype != torch.bfloat16 or sum(p.numel() for p in model.parameters()) != record["params"]:
        raise ValueError(f"Unexpected physical model structure for {role}")
    print("verified", role, record["params"], flush=True)
    return model.to(device)


def audit_case(model, baseline, candidate, engine, prefix, suffix):
    device = model.device
    tokens = torch.tensor(suffix, device=device).reshape(-1, 1, 1)
    locations = torch.arange(len(prefix), len(prefix) + len(suffix), device=device, dtype=torch.int32).reshape(-1, 1)
    inputs = layer_input(model, baseline, prefix, tokens[0], locations[0], nullcontext)
    probes = normalized_probe(engine, inputs)
    native = forced(baseline, prefix, tokens, locations, nullcontext)
    fused = forced(candidate, prefix, tokens, locations, nullcontext)
    exact = [bitwise(a, b) for a, b in zip(native, fused, strict=True)]
    greedy_native = free(baseline, prefix, locations, nullcontext)
    greedy_fused = free(candidate, prefix, locations, nullcontext)
    probe_count = sum(item["bitwise"] for group in probes.values() for item in group)
    total_probes = sum(len(group) for group in probes.values())
    if not bool(torch.isfinite(native).all() and torch.isfinite(fused).all()):
        raise ValueError("Non-finite logits in the same student comparison")
    return {
        "normalized_layers": probes,
        "normalized_exact_count": probe_count,
        "normalized_total": total_probes,
        "full_vocab_exact_by_position": exact,
        "native_logits_sha256": byte_sha(native),
        "fused_logits_sha256": byte_sha(fused),
        "max_absolute_logit_delta": float((native.float() - fused.float()).abs().max()),
        "native_free_ids": greedy_native,
        "fused_free_ids": greedy_fused,
        "precision_gate": probe_count == total_probes and all(exact) and greedy_native == greedy_fused,
    }


@torch.inference_mode()
def run(device):
    lock, cases = protocol()
    if OUT.exists():
        raise FileExistsError(OUT)
    torch.cuda.set_device(device)
    torch.use_deterministic_algorithms(True)
    available, _ = torch.cuda.mem_get_info(device)
    if available < 30 * 1024**3:
        raise RuntimeError("Three graphs with two resident models need 30 GiB free")
    output = {
        "protocol_sha256": sha(LOCK),
        "gpu_start": gpu_snapshot(device),
        "cases": {},
        "round_orders": [],
        "before_models_bytes": torch.cuda.memory_allocated(device),
    }
    model = verified_model(lock, "ffn128", device)
    baseline = CompactOlmo3Decoder(model, lock["context_cache"])
    runtime = CompactOlmo3DecodeNormPairs(model)
    candidate = CompactOlmo3Decoder(model, lock["context_cache"], runtime=runtime)
    output["runtime_tables_bytes"] = runtime.resident_extra_bytes
    output["after_student_graphs_bytes"] = torch.cuda.memory_allocated(device)
    for name, (prefix, suffix) in cases.items():
        audit = audit_case(model, baseline, candidate, runtime, prefix, suffix)
        output["cases"][name] = {"audit": audit, "raw_rounds": []}
        write_json(OUT, output)
        print("precision", name, audit["normalized_exact_count"], len(audit["full_vocab_exact_by_position"]),
              sum(audit["full_vocab_exact_by_position"]), audit["precision_gate"], flush=True)
    output["precision_gate"] = all(case["audit"]["precision_gate"] for case in output["cases"].values())
    if not output["precision_gate"]:
        output["gpu_final"] = gpu_snapshot(device)
        write_json(OUT, output)
        return
    torch.cuda.empty_cache()
    available, _ = torch.cuda.mem_get_info(device)
    if available < 15 * 1024**3:
        raise RuntimeError("Shared device no longer has room for the dense decoder")
    dense = verified_model(lock, "dense", device)
    dense_decoder = CompactOlmo3Decoder(dense, lock["context_cache"])
    arms = dict(zip(ROLES, (dense_decoder, baseline, candidate), strict=True))
    output["all_models_graphs_bytes"] = torch.cuda.memory_allocated(device)
    for rep in range(-WARMUP_ROUNDS, ROUNDS):
        offset = rep % len(ROLES)
        roles = ROLES[offset:] + ROLES[:offset]
        if rep >= 0:
            output["round_orders"].append(list(roles))
        for name, (prefix, suffix) in cases.items():
            samples = {role: measure(arms[role], prefix, suffix) for role in roles}
            if rep >= 0:
                output["cases"][name]["raw_rounds"].append(samples)
        if rep >= 0:
            write_json(OUT, output)
            print("round", rep+1, {n: {r: round(m["request_ms"], 2)
                                      for r, m in case["raw_rounds"][-1].items()}
                                   for n, case in output["cases"].items()}, flush=True)
    role_mapping = dict(zip(original.ROLES, ROLES, strict=True))
    for case in output["cases"].values():
        rounds = [{before: row[after] for before, after in role_mapping.items()}
                  for row in case["raw_rounds"]]
        summary = original.summarize(rounds)
        for metric, value in summary.items():
            if "median_ms" in value:
                value["median_ms"] = {role_mapping[key]: result for key, result in value["median_ms"].items()}
                value["contrasts"] = {"_vs_".join(role_mapping[r] for r in key.split("_vs_")): result
                                      for key, result in value["contrasts"].items()}
            else:
                summary[metric] = {role_mapping[key]: result for key, result in value.items()}
        case["summary"] = summary
    output["gpu_final"] = gpu_snapshot(device)
    write_json(OUT, output)
    print("complete", sha(OUT), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["freeze", "run"])
    parser.add_argument("--device", default="cuda:3")
    args = parser.parse_args()
    torch.set_num_threads(4)
    if args.stage == "freeze":
        protocol()
        print(sha(LOCK))
    elif os.environ.get("CUBLAS_WORKSPACE_CONFIG") == ":4096:8":
        run(torch.device(args.device))
    else:
        raise ValueError("Use the established deterministic CUDA workspace")
