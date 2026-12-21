"""Validate exact OLMo 3 prefill restoration with the preexisting FFN128 decode graph."""

import argparse
import os
from contextlib import ExitStack, nullcontext
from hashlib import sha256
from pathlib import Path

import torch
from bench_olmo2_decode_fusion import bitwise, forced, free
from bench_olmo_bpe_native import gpu_snapshot
from tokenizers import Tokenizer

from drydistill.compact_olmo3_decode_norm import CompactOlmo3DecodeNormPairs, CompactOlmo3Decoder
from drydistill.compact_projection_prefill import CompactPrefillRows
from drydistill.eval_data import read_jsonl
from scripts import bench_fused_qk_ffn_compact_norm as decode
from scripts import bench_fused_qk_ffn_native as native
from scripts.confirm_olmo2_decode_norm import fingerprint, old_ids, byte_sha
from scripts.ifeval_run import sha, verify, write_json
from scripts.math_code_readiness import read_json

ROOT = decode.FOLDER.parent / "math_delta_path_qk_ffn_prefill_norm"
LOCK, OUT = ROOT / "protocol.json", ROOT / "result.json"
PRIOR_SHA = "a8a197ed5bf7c5bd2904050cdebbca67b896cddb726d77071d56f587232d1ae6"
PREFIX_LENGTHS = {"c4": 512, "pg19": 800}
NAMESPACE = "drydistill/olmo3-math-code-prefill-norm-independent/v1/"
ROLES = ("dense", "decode_only", "prefill_decode")
ROUNDS = 9


def protocol():
    parent, _ = decode.protocol()
    verify(decode.OUT, PRIOR_SHA)
    verified_result = read_json(decode.OUT)
    if verified_result["protocol_sha256"] != sha(decode.LOCK) or not verified_result["precision_gate"]:
        raise ValueError("The compact decode stage has to be the sealed exact runtime")
    exclude_protocols = (*native.TIMING_PLANS, native.LOCK, decode.LOCK)
    ids = set().union(*(set(old_ids(read_json(path))) for path in exclude_protocols))
    tokenizer = Tokenizer.from_file(str(native.PATHS["ffn128"] / "tokenizer.json"))
    dense_tokenizer = Tokenizer.from_file(str(native.PATHS["dense"] / "tokenizer.json"))
    inputs, specs = {}, {}
    for name, length in PREFIX_LENGTHS.items():
        source = native.CORPUS[name][0]
        rows = list(read_jsonl(source))
        excluded_heads = {fingerprint(tokenizer.encode(row["text"], add_special_tokens=False).ids[:256])
                          for row in rows if row["id"] in ids}
        ordered = sorted(rows, key=lambda r: sha256((NAMESPACE + name + "/" + r["id"]).encode()).digest())
        end = length + parent["decode_steps"]
        if end > parent["context_cache"]:
            raise ValueError("Request would exceed the original Flash cache")
        for row in ordered:
            if row["id"] in ids:
                continue
            tokens = tokenizer.encode(row["text"], add_special_tokens=False).ids
            if len(tokens) < end or fingerprint(tokens[:256]) in excluded_heads:
                continue
            if dense_tokenizer.encode(row["text"], add_special_tokens=False).ids[:end] != tokens[:end]:
                raise ValueError("Native tokenizers differ on the new comparison")
            prefix, suffix = tokens[:length], tokens[length:end]
            inputs[name] = (prefix, suffix)
            specs[name] = {
                "id": row["id"], "dataset": str(source), "data_sha256": sha(source), "prompt_tokens": length,
                "prefix_sha256": fingerprint(prefix), "first_256_sha256": fingerprint(prefix[:256]),
                "suffix_sha256": fingerprint(suffix),
            }
            break
        if name not in inputs:
            raise ValueError(f"No independent prefix in {name}")
    files = [Path(__file__), decode.LOCK, decode.OUT, native.LOCK,
             Path("src/drydistill/compact_projection_prefill.py"), Path("src/drydistill/compact_olmo3_decode_norm.py")]
    lock = native.seal(LOCK, {
        "source_sha256": {str(file): sha(file) for file in files},
        "excluded_protocols": {str(file): sha(file) for file in exclude_protocols},
        "excluded_document_ids": sorted(ids),
        "selection_namespace": NAMESPACE,
        "cases": specs,
        "checkpoints": parent["checkpoints"],
        "context_cache": parent["context_cache"],
        "batch": parent["batch"],
        "decode_steps": parent["decode_steps"],
        "paired_rounds": ROUNDS,
        "roles": list(ROLES),
        "precision_gate": "The original native student and the combination must agree bitwise on all full-vocab "
                          "BF16 vectors at the 65 fixed positions and all 64 free IDs on each independent prefix. "
                          "Compare decode-only and combo to localize the prefill intervention, and compare each "
                          "original/restore projection on identical native prefill activations including the energy slot.",
        "timing": "Warm each arm once on both requests. Same single-token whole-model CUDA Graph for both students "
                  "on one set of weights and one cache. Dense has its own graph and cache, same granularity. "
                  "Measure prefill and first ID, standard synchronous steps, total request with CUDA events and wall time. "
                  "Run nine rotated pairs only if precision passed.",
        "near_dense_request_upper_percent": 5.0,
    })
    return lock, inputs


def write_checks(decoder, prefix, suffix, scope):
    device = decoder.device
    tokens = torch.tensor(suffix, device=device).reshape(-1, 1, 1)
    locations = torch.arange(len(prefix), len(prefix) + len(suffix), device=device, dtype=torch.int32).reshape(-1, 1)
    logits = forced(decoder, prefix, tokens, locations, scope)
    if not bool(torch.isfinite(logits).all()):
        raise ValueError("Non-finite logits in the exact gate")
    return logits, free(decoder, prefix, locations, scope)


def compare(a, b):
    scores_a, ids_a = a
    scores_b, ids_b = b
    flags = [bitwise(x, y) for x, y in zip(scores_a, scores_b, strict=True)]
    return {
        "position_bitwise": flags, "a_logits_sha256": byte_sha(scores_a), "b_logits_sha256": byte_sha(scores_b),
        "max_abs_delta": float((scores_a.float() - scores_b.float()).abs().max()),
        "free_a": ids_a, "free_b": ids_b, "exact": all(flags) and ids_a == ids_b,
    }


def prefill_projections(decoder, runtime, prefix):
    probes = {}

    def compare_layer(label, restored):
        def record(_module, args, reference):
            hidden = args[0]
            if not restored.supports(hidden):
                probes[label] = {"used_restore": False, "input_shape": list(hidden.shape)}
                return
            fused = restored.forward(hidden)
            energy = restored.module.energy_slot
            mismatch = reference.view(torch.int16) != fused.view(torch.int16)
            wrong = int(mismatch.sum())
            wrong_energy = int(mismatch[..., energy].sum())
            probes[label] = {
                "used_restore": True, "bitwise": wrong == 0, "changed_coordinates": wrong,
                "changed_energy_slot": wrong_energy, "changed_other_coords": wrong - wrong_energy,
                "max_abs": float((reference.float() - fused.float()).abs().max()), "input_shape": list(hidden.shape),
            }
        return record

    with ExitStack() as exits:
        for layer, pair in enumerate(runtime.pairs):
            for role, projection in (("q", pair.query), ("k", pair.key)):
                exits.callback(projection.module.register_forward_hook(compare_layer(f"{layer+1}_{role}", projection)).remove)
        decoder.prefill([prefix], [0])
    return probes


def estimate(rounds):
    aliases = dict(zip(native.ROLES, ROLES, strict=True))
    shaped = [{old: records[new] for old, new in aliases.items()} for records in rounds]
    summary = native.summarize(shaped)
    for metric, values in summary.items():
        if "median_ms" not in values:
            summary[metric] = {aliases[key]: value for key, value in values.items()}
            continue
        values["median_ms"] = {aliases[key]: value for key, value in values["median_ms"].items()}
        values["contrasts"] = {"_vs_".join(aliases[k] for k in key.split("_vs_")): value
                               for key, value in values["contrasts"].items()}
    return summary


@torch.inference_mode()
def run(device):
    lock, inputs = protocol()
    if OUT.exists():
        raise FileExistsError(OUT)
    torch.cuda.set_device(device)
    torch.use_deterministic_algorithms(True)
    if torch.cuda.mem_get_info(device)[0] < 30 * 1024**3:
        raise RuntimeError("Need room for the dense and student CUDA graphs")
    output = {"protocol_sha256": sha(LOCK), "gpu_start": gpu_snapshot(device), "cases": {}, "orders": []}
    model = decode.verified_model(lock, "ffn128", device)
    cache_length = lock["context_cache"]
    original = CompactOlmo3Decoder(model, cache_length)
    decode_runtime = CompactOlmo3DecodeNormPairs(model)
    student = CompactOlmo3Decoder(model, cache_length, runtime=decode_runtime)
    prefill_runtime = CompactPrefillRows(model)
    prefill_extra = sum(t.numel() * t.element_size() for pair in prefill_runtime.pairs
                        for proj in (pair.query, pair.key) for t in (proj.inverse, proj.diagonal))
    output["runtime_tables_bytes"] = {"decode": decode_runtime.resident_extra_bytes, "prefill": prefill_extra}
    for case, (prefix, suffix) in inputs.items():
        baseline = write_checks(original, prefix, suffix, nullcontext)
        decode_only = write_checks(student, prefix, suffix, nullcontext)
        combo = write_checks(student, prefix, suffix, prefill_runtime.active)
        projection_probe = prefill_projections(original, prefill_runtime, prefix)
        all_projections = len(projection_probe) == len(model.model.layers) * 2 and all(
            value.get("bitwise", False) for value in projection_probe.values()
        )
        source_comparison = compare(baseline, combo)
        decode_comparison = compare(baseline, decode_only)
        prefill_comparison = compare(decode_only, combo)
        output["cases"][case] = {
            "original_vs_combo": source_comparison, "original_vs_decode": decode_comparison,
            "decode_vs_combo": prefill_comparison, "prefill_projections": projection_probe,
            "exact": all_projections and source_comparison["exact"] and decode_comparison["exact"]
                     and prefill_comparison["exact"],
            "raw_rounds": [],
        }
        print("precision", case, all_projections, sum(source_comparison["position_bitwise"]),
              sum(prefill_comparison["position_bitwise"]), output["cases"][case]["exact"], flush=True)
        write_json(OUT, output)
    output["precision_gate"] = all(case["exact"] for case in output["cases"].values())
    if not output["precision_gate"]:
        output["gpu_final"] = gpu_snapshot(device)
        write_json(OUT, output)
        return
    del original, baseline, decode_only, combo
    torch.cuda.empty_cache()
    if torch.cuda.mem_get_info(device)[0] < 15 * 1024**3:
        raise RuntimeError("External occupancy grew before dense load")
    dense = decode.verified_model(lock, "dense", device)
    dense_decoder = CompactOlmo3Decoder(dense, cache_length)
    arms = {"dense": (dense_decoder, nullcontext), "decode_only": (student, nullcontext),
            "prefill_decode": (student, prefill_runtime.active)}
    for rep in range(-1, ROUNDS):
        offset = rep % len(ROLES)
        order = ROLES[offset:] + ROLES[:offset]
        if rep >= 0:
            output["orders"].append(list(order))
        for case, (prefix, suffix) in inputs.items():
            samples = {}
            for role in order:
                engine, scope = arms[role]
                with scope():
                    samples[role] = native.measure(engine, prefix, suffix)
            if rep >= 0:
                output["cases"][case]["raw_rounds"].append(samples)
        if rep >= 0:
            print("round", rep+1, {n: {r: round(m["request_ms"], 2)
                                      for r, m in detail["raw_rounds"][-1].items()}
                                   for n, detail in output["cases"].items()}, flush=True)
            write_json(OUT, output)
    for case in output["cases"].values():
        case["summary"] = estimate(case["raw_rounds"])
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
        plan, _ = protocol()
        print(sha(LOCK), plan["cases"])
    elif os.environ.get("CUBLAS_WORKSPACE_CONFIG") == ":4096:8":
        run(torch.device(args.device))
    else:
        raise ValueError("Use the established deterministic CUDA workspace")
