"""Test exact energy-slot materialization in the existing OLMo 3 FFN128 decode graph."""

import argparse
import os
from contextlib import nullcontext
from pathlib import Path

import torch
from bench_olmo2_decode_fusion import bitwise, layer_input
from bench_olmo_bpe_native import gpu_snapshot

from drydistill.compact_olmo3_decode_norm import CompactOlmo3DecodeNormPairs, CompactOlmo3Decoder
from drydistill.compact_olmo3_energy import CompactOlmo3EnergyPairs
from drydistill.compact_projection_prefill import CompactPrefillRows
from scripts import bench_fused_qk_ffn_compact_norm as decode
from scripts import bench_fused_qk_ffn_native as native
from scripts import confirm_fused_qk_ffn_prefill_norm as combo
from scripts.ifeval_run import sha, verify, write_json
from scripts.math_code_readiness import read_json

FOLDER = combo.ROOT.parent / "math_delta_path_qk_ffn_energy"
LOCK, OUT = FOLDER / "protocol.json", FOLDER / "result.json"
PRIOR_SHA = "bb255b366a621f3346ba8bdb3b0a750793b165e1505eb3207c792e4ff34155a6"
ROLES = ("dense", "prefill_decode", "fused_energy")
ROUNDS = 9


def freeze():
    parent, inputs = combo.protocol()
    verify(combo.OUT, PRIOR_SHA)
    prior = read_json(combo.OUT)
    if prior["protocol_sha256"] != sha(combo.LOCK) or not prior["precision_gate"]:
        raise ValueError("Expected the fixed exact prefill plus decode experiment")
    files = [
        Path(__file__), combo.LOCK, combo.OUT, Path("src/drydistill/compact_olmo3_energy.py"),
        Path("src/drydistill/compact_decode_norm.py"), Path("src/drydistill/compact_olmo3_decode_norm.py"),
    ]
    lock = native.seal(LOCK, {
        "source_sha256": {str(path): sha(path) for path in files},
        "cases": parent["cases"],
        "checkpoints": parent["checkpoints"],
        "context_cache": parent["context_cache"],
        "batch": parent["batch"],
        "decode_steps": parent["decode_steps"],
        "rounds": ROUNDS,
        "roles": list(ROLES),
        "change": "Move only each scalar FP32 sqrt and round-to-nearest-even BF16 materialization into the first "
                  "paired restored-squares kernel. BF16 GEMVs, rank and diagonal FP32 reductions and their addition, "
                  "FP32 RMS reductions, gain and final BF16 writeback retain the validated operators.",
        "precision": "Both independent real prefixes, compare same-weight two graphs: all 64 first-real-step Q/K "
                     "norm projections, all 65 forced full-vocabulary BF16 vectors, and all 64 free IDs must match. "
                     "Also match the archived combined-graph logits SHA and the free IDs on both prefixes.",
        "timing": "Dense, exact previous combined FFN128, and new FFN128 scalar fusion use B1 whole-step graphs, "
                  "same cache and 64 original continuation tokens. Both students use the same optimized prefill. "
                  "Perform one warm round and nine rotated paired time rounds.",
        "near_dense_request_upper_percent": 5.0,
    })
    return lock, inputs, prior


def audit_layers(student, reference, proposed, model, prefix, suffix):
    token = torch.tensor([[suffix[0]]], device=student.device)
    at = torch.tensor([len(prefix)], device=student.device, dtype=torch.int32)
    states = layer_input(model, student, prefix, token, at, nullcontext)
    rows = []
    for i, (old, new) in enumerate(zip(reference.pairs, proposed.pairs, strict=True)):
        tensors = zip(old.normalized(states[i]), new.normalized(states[i]), strict=True)
        rows.append([bitwise(a, b) for a, b in tensors])
    return rows


def estimate(rounds):
    aliases = dict(zip(native.ROLES, ROLES, strict=True))
    summary = native.summarize([{old: row[new] for old, new in aliases.items()} for row in rounds])
    for metric, values in summary.items():
        if "median_ms" not in values:
            summary[metric] = {aliases[k]: v for k, v in values.items()}
            continue
        values["median_ms"] = {aliases[k]: v for k, v in values["median_ms"].items()}
        values["contrasts"] = {"_vs_".join(aliases[key] for key in key_pair.split("_vs_")): value
                               for key_pair, value in values["contrasts"].items()}
    return summary


@torch.inference_mode()
def run(device):
    lock, cases, prior = freeze()
    if OUT.exists():
        raise FileExistsError(OUT)
    torch.cuda.set_device(device)
    torch.use_deterministic_algorithms(True)
    if torch.cuda.mem_get_info(device)[0] < 30 * 1024**3:
        raise RuntimeError("Need 30 GiB free for two models and three graphs")
    output = {"protocol_sha256": sha(LOCK), "gpu_start": gpu_snapshot(device), "round_orders": [], "cases": {}}
    model = decode.verified_model(lock, "ffn128", device)
    prefill = CompactPrefillRows(model)
    reference = CompactOlmo3DecodeNormPairs(model)
    proposed = CompactOlmo3EnergyPairs(model)
    context = lock["context_cache"]
    old_student = CompactOlmo3Decoder(model, context, runtime=reference)
    new_student = CompactOlmo3Decoder(model, context, runtime=proposed)
    output["tables_bytes"] = {"previous": reference.resident_extra_bytes, "new": proposed.resident_extra_bytes}
    for name, (prompt, suffix) in cases.items():
        before = combo.write_checks(old_student, prompt, suffix, prefill.active)
        after = combo.write_checks(new_student, prompt, suffix, prefill.active)
        audit = combo.compare(before, after)
        probes = audit_layers(old_student, reference, proposed, model, prompt, suffix)
        prior_case = prior["cases"][name]["decode_vs_combo"]
        archived = (prior_case["b_logits_sha256"] == audit["a_logits_sha256"]
                    and prior_case["free_b"] == audit["free_a"])
        layer_count = sum(sum(row) for row in probes)
        exact = audit["exact"] and archived and layer_count == 2 * len(model.model.layers)
        output["cases"][name] = {
            "audit": audit, "normalized_qk_bitwise": probes, "matches_archive": archived,
            "normalized_qk_exact_count": layer_count, "precision_gate": exact, "raw_rounds": [],
        }
        print("precision", name, layer_count, sum(audit["position_bitwise"]), archived, exact, flush=True)
        write_json(OUT, output)
    output["precision_gate"] = all(row["precision_gate"] for row in output["cases"].values())
    if not output["precision_gate"]:
        output["gpu_final"] = gpu_snapshot(device)
        write_json(OUT, output)
        return

    torch.cuda.empty_cache()
    if torch.cuda.mem_get_info(device)[0] < 15 * 1024**3:
        raise RuntimeError("External occupancy grew before dense load")
    dense_model = decode.verified_model(lock, "dense", device)
    dense = CompactOlmo3Decoder(dense_model, context)
    arms = {"dense": (dense, nullcontext), "prefill_decode": (old_student, prefill.active),
            "fused_energy": (new_student, prefill.active)}
    for rep in range(-1, ROUNDS):
        offset = rep % len(ROLES)
        order = ROLES[offset:] + ROLES[:offset]
        if rep >= 0:
            output["round_orders"].append(list(order))
        for name, (prompt, suffix) in cases.items():
            observations = {}
            for role in order:
                mechanism, scope = arms[role]
                with scope():
                    observations[role] = native.measure(mechanism, prompt, suffix)
            if rep >= 0:
                output["cases"][name]["raw_rounds"].append(observations)
        if rep >= 0:
            print("round", rep + 1, {name: {r: round(v["request_ms"], 2)
                                           for r, v in data["raw_rounds"][-1].items()}
                                     for name, data in output["cases"].items()}, flush=True)
            write_json(OUT, output)
    for row in output["cases"].values():
        row["summary"] = estimate(row["raw_rounds"])
    output["gpu_final"] = gpu_snapshot(device)
    write_json(OUT, output)
    print("complete", sha(OUT), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("freeze", "run"))
    cli.add_argument("--device", default="cuda:3")
    args = cli.parse_args()
    torch.set_num_threads(4)
    if args.stage == "freeze":
        freeze()
        print(sha(LOCK))
    elif os.environ.get("CUBLAS_WORKSPACE_CONFIG") == ":4096:8":
        run(torch.device(args.device))
    else:
        raise ValueError("Use the established deterministic CUDA workspace")
