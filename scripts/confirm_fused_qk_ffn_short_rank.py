"""Confirm the frozen FFN128 runtime on two previously untimed real prefixes."""

import argparse
import os
from contextlib import nullcontext
from hashlib import sha256
from itertools import permutations
from pathlib import Path

import torch
from bench_olmo_bpe_native import gpu_snapshot
from tokenizers import Tokenizer

from drydistill.compact_olmo3_decode_norm import CompactOlmo3DecodeNormPairs, CompactOlmo3Decoder
from drydistill.compact_olmo3_short_rank import CompactOlmo3ShortRankPairs
from drydistill.compact_projection_prefill import CompactPrefillRows
from drydistill.eval_data import read_jsonl
from scripts import bench_fused_qk_ffn_compact_norm as decode
from scripts import bench_fused_qk_ffn_energy as energy
from scripts import bench_fused_qk_ffn_native as native
from scripts import bench_fused_qk_ffn_short_rank as rank
from scripts import confirm_fused_qk_ffn_prefill_norm as combo
from scripts.confirm_olmo2_decode_norm import fingerprint, old_ids
from scripts.ifeval_run import sha, verify, write_json
from scripts.math_code_readiness import read_json

ROOT = rank.FOLDER.parent / "math_delta_path_qk_ffn_short_rank_independent"
LOCK, OUT = ROOT / "protocol.json", ROOT / "result.json"
PRIOR_SHA = "b7c5f84ddd8e707cfaae629754418cc257757ab2c04a08b9b12840a2a6c8f9e8"
NAMESPACE = "drydistill/olmo3-ffn128-short-rank-confirm/v1/"
LENGTHS = {"c4": 640, "pg19": 832}
ROLES = ("dense", "old_combo", "short_rank")
ORDERS = list(permutations(ROLES)) * 3 + [ROLES, ROLES[::-1]]
NEAR_DENSE_LIMIT = 5.0


def exclusions():
    if LOCK.exists():
        return tuple(Path(path) for path in read_json(LOCK)["excluded_protocols"])
    query = Path("reports/query_compact")
    timing_dirs = (
        "olmo2_whole_graph", "olmo2_decode_fusion", "olmo2_decode_norm", "olmo2_decode_norm_independent",
        "olmo2_decode_norm_b2", "olmo2_aligned_prefill", "olmo2_prefill_restore", "qwen15b_ffn_ridge_fold/native_runtime",
        "qwen15b_full_vocab_dedup/native_runtime", "direct_prefill", "head_major_decode",
        "olmo3_bpe_vocab_body_channel_swaps/runtime_mask_graph", "olmo3_bpe_vocab_body_channel_swaps/runtime_mask_prefill",
    )
    files = {path for name in timing_dirs for path in (query / name).rglob("*.json")}
    relevant = {*native.TIMING_PLANS, native.LOCK, decode.LOCK, combo.LOCK, energy.LOCK, rank.LOCK}
    return tuple(sorted(relevant | files))


def freeze():
    parent, _, _ = rank.freeze()
    verify(rank.OUT, PRIOR_SHA)
    evidence = read_json(rank.OUT)
    if evidence["protocol_sha256"] != sha(rank.LOCK) or not evidence["precision_gate"]:
        raise ValueError("Expected the sealed exact rank-8 development run")
    plans = exclusions()
    excluded = set().union(*(set(old_ids(read_json(path))) for path in plans))
    token_paths = {r: native.PATHS[r] / "tokenizer.json" for r in ("ffn128", "dense")}
    tok = {r: Tokenizer.from_file(str(p)) for r, p in token_paths.items()}
    corpora = {name: native.CORPUS[name][0] for name in LENGTHS}
    other_pg = tuple(Path("data") / size / f"wiki_pg19_{split}.jsonl"
                     for size, split in (("pg19", "test"), ("pg19", "validation"), ("pg19_long", "test")))
    excluded_starts = set()
    for file in (*corpora.values(), *other_pg):
        excluded_starts.update(fingerprint(tok["ffn128"].encode(r["text"], add_special_tokens=False).ids[:256])
                               for r in read_jsonl(file) if r["id"] in excluded)
    cases, inputs = {}, {}
    for name, length in LENGTHS.items():
        corpus = corpora[name]
        end = length + parent["decode_steps"]
        if end > parent["context_cache"]:
            raise ValueError("Independent request exceeds the original KV capacity")
        ordered = sorted(read_jsonl(corpus), key=lambda r: sha256((NAMESPACE + name + "/" + r["id"]).encode()).digest())
        for row in ordered:
            if row["id"] in excluded:
                continue
            tokens = tok["ffn128"].encode(row["text"], add_special_tokens=False).ids
            first = fingerprint(tokens[:256])
            if len(tokens) < end or first in excluded_starts:
                continue
            if tok["dense"].encode(row["text"], add_special_tokens=False).ids[:end] != tokens[:end]:
                raise ValueError("Native tokenizers diverge on the selected request")
            prefix, suffix = tokens[:length], tokens[length:end]
            inputs[name] = (prefix, suffix)
            cases[name] = {"id": row["id"], "data": str(corpus), "data_sha256": sha(corpus), "prefix_tokens": length,
                           "prefix_sha256": fingerprint(prefix), "first_256_sha256": first, "suffix_sha256": fingerprint(suffix)}
            break
        if name not in cases:
            raise ValueError(f"No eligible independent native request for {name}")
    files = [Path(__file__), rank.LOCK, rank.OUT, Path("src/drydistill/compact_olmo3_short_rank.py"), *token_paths.values()]
    record = native.seal(LOCK, {
        "sources": {str(p): sha(p) for p in files}, "excluded_protocols": {str(p): sha(p) for p in plans},
        "excluded_document_ids": sorted(excluded), "excluded_first_256_sha256": sorted(excluded_starts),
        "extra_dedup_corpus_sha256": {str(p): sha(p) for p in other_pg}, "namespace": NAMESPACE, "cases": cases,
        "checkpoints": parent["checkpoints"], "batch": parent["batch"], "context_cache": parent["context_cache"],
        "decode_steps": parent["decode_steps"], "arms": list(ROLES), "warmup": list(ROLES[::-1]),
        "orders": [list(order) for order in ORDERS],
        "precision": "Same FFN128 model only. Bitwise FP32 hidden squares and both low-rank sums, BF16 normalized "
                     "first-step Q/K, all 65 fixed full-vocabulary BF16 vectors and 64 free greedy IDs per request.",
        "primary": "The rate of change in whole-request wall-clock medians versus dense, paired round bootstrap. "
                   "Both 95% upper endpoints must be <= +5%. Fix 20 rounds before either timing. Every pair leads "
                   "exactly 10 times. CUDA events, first token and incremental latency are supplemental.",
        "near_dense_request_upper_percent": NEAR_DENSE_LIMIT,
    })
    return record, inputs


@torch.inference_mode()
def run(device):
    if OUT.exists():
        raise FileExistsError(OUT)
    lock, inputs = freeze()
    torch.cuda.set_device(device)
    torch.use_deterministic_algorithms(True)
    if torch.cuda.mem_get_info(device)[0] < 30 * 1024**3:
        raise RuntimeError("Need 30 GiB free for the original dense and student graphs")
    output = {"protocol_sha256": sha(LOCK), "gpu_start": gpu_snapshot(device), "cases": {},
              "round_orders": [], "gpu_snapshots": []}
    student = decode.verified_model(lock, "ffn128", device)
    prefill = CompactPrefillRows(student)
    reference = CompactOlmo3DecodeNormPairs(student)
    candidate = CompactOlmo3ShortRankPairs(student)
    ctx = lock["context_cache"]
    before = CompactOlmo3Decoder(student, ctx, runtime=reference)
    after = CompactOlmo3Decoder(student, ctx, runtime=candidate)
    for name, (prefix, suffix) in inputs.items():
        local, _ = rank.local_gate(student, before, reference, candidate, prefix, suffix, prefill.active)
        old = combo.write_checks(before, prefix, suffix, prefill.active)
        new = combo.write_checks(after, prefix, suffix, prefill.active)
        graph = combo.compare(old, new)
        exact = graph["exact"] and all(x["hidden_square_exact"] and all(x["rank_exact"])
                                       and all(x["normalized_qk_exact"]) for x in local)
        output["cases"][name] = {"precision_gate": exact, "local": local, "graph": graph, "raw_rounds": []}
        print("precision", name, sum(graph["position_bitwise"]), exact, flush=True)
        write_json(OUT, output)
    output["precision_gate"] = all(case["precision_gate"] for case in output["cases"].values())
    if not output["precision_gate"]:
        output["gpu_final"] = gpu_snapshot(device)
        write_json(OUT, output)
        return

    torch.cuda.empty_cache()
    if torch.cuda.mem_get_info(device)[0] < 15 * 1024**3:
        raise RuntimeError("Shared occupancy increased before dense placement")
    dense = CompactOlmo3Decoder(decode.verified_model(lock, "dense", device), ctx)
    arms = {"dense": (dense, nullcontext), "old_combo": (before, prefill.active),
            "short_rank": (after, prefill.active)}
    for trial, order in enumerate([lock["warmup"], *lock["orders"]]):
        cohort_order = tuple(inputs) if trial % 2 else tuple(reversed(inputs))
        for name in cohort_order:
            prefix, suffix = inputs[name]
            measurements = {}
            for role in order:
                engine, scope = arms[role]
                with scope():
                    measurements[role] = native.measure(engine, prefix, suffix)
            if trial:
                output["cases"][name]["raw_rounds"].append(measurements)
        if trial:
            output["round_orders"].append(order)
            if trial in (1, 5, 10, 15, 20):
                output["gpu_snapshots"].append({"round": trial, "gpu": gpu_snapshot(device)})
            print("round", trial, {name: {r: round(m["request_ms"], 2) for r, m in q["raw_rounds"][-1].items()}
                                   for name, q in output["cases"].items()}, flush=True)
            write_json(OUT, output)
    for case in output["cases"].values():
        case["timing"] = rank.estimate(case["raw_rounds"], rank.TIMING_FIELDS, ROLES)
        upper = case["timing"]["request_ms"]["paired_vs"]["dense"]["paired_95_percent"][1]
        case["near_dense"] = upper <= lock["near_dense_request_upper_percent"]
    output["near_dense_both"] = all(case["near_dense"] for case in output["cases"].values())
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
        record, _ = freeze()
        print(sha(LOCK), record["cases"])
    elif os.environ.get("CUBLAS_WORKSPACE_CONFIG") == ":4096:8":
        run(torch.device(args.device))
    else:
        raise ValueError("Use the established deterministic CUDA workspace")
