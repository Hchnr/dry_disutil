"""Frozen two-request Flash timing for the unchanged 5.0116% FFN128 student."""

import argparse
import gc
import os
from contextlib import ExitStack, nullcontext
from hashlib import sha256
from itertools import permutations
from pathlib import Path
from time import perf_counter

import torch
from bench_olmo2_decode_fusion import bitwise
from bench_olmo_bpe_native import gpu_snapshot
from tokenizers import Tokenizer

from drydistill.compact_olmo3_b2 import CompactOlmo3B2Pairs, Olmo3B2Decoder
from drydistill.compact_projection_prefill import CompactPrefillRows
from drydistill.eval_data import read_jsonl
from scripts import bench_fused_qk_ffn_compact_norm as loader
from scripts import bench_fused_qk_ffn_native as runtime
from scripts import bench_fused_qk_ffn_short_rank as stats
from scripts import confirm_fused_qk_ffn_prefill_rms as b1
from scripts import confirm_fused_qk_ffn_short_rank as prior_inputs
from scripts.confirm_olmo2_decode_norm import byte_sha, fingerprint, old_ids
from scripts.ifeval_run import sha, verify, write_json
from scripts.math_code_readiness import read_json

ROOT = b1.ROOT.parent / "math_delta_path_ffn128_b2"
LOCK, OUT = ROOT / "protocol.json", ROOT / "result.json"
PRIOR_SHA = "6f4f2cee949b932cb70b98829f980408ac6eadc90f40a1b405a714672eb6ab0c"
NAMESPACE = "drydistill/olmo3-ffn128-shared-b2-confirm/v1/"
LENGTHS = {"c4": 640, "pg19": 960}
BATCH, STEPS, CONTEXT = 2, 64, 1024
ROLES = ("dense", "native_ffn128", "optimized_ffn128")
ORDERS = list(permutations(ROLES)) * 2
MODES = ("short_rank_and_paired_prefill", "separate_rank_and_paired_prefill",
         "separate_rank_and_legacy_prefill")


def freeze():
    source, _, _, _ = b1.freeze()
    verify(b1.OUT, PRIOR_SHA)
    original = read_json(b1.OUT)
    if original["protocol_sha256"] != sha(b1.LOCK) or not all(
        case["precision_gate"] for case in original["independent"].values()
    ):
        raise ValueError("Expected the same physical FFN128 with a sealed exact B1 runtime")
    earlier = read_json(prior_inputs.LOCK)
    used = set(old_ids(earlier)) | set(old_ids(source))
    heads = set(earlier["excluded_first_256_sha256"]) | set(source["excluded_first_256_sha256"])
    heads.update(case["first_256_sha256"] for case in source["independent_cases"].values())
    token_paths = {role: runtime.PATHS[role] / "tokenizer.json" for role in ("dense","ffn128")}
    tok = {r: Tokenizer.from_file(str(p)) for r,p in token_paths.items()}
    inputs, cases = {}, {}
    for name, length in LENGTHS.items():
        path = runtime.CORPUS[name][0]
        end = length + STEPS
        if end > CONTEXT:
            raise ValueError("Frozen batch would exceed fixed KV capacity")
        rows = sorted(read_jsonl(path), key=lambda r: sha256((NAMESPACE + name + "/" + r["id"]).encode()).digest())
        prefixes, suffixes, records = [], [], []
        for r in rows:
            if r["id"] in used:
                continue
            tokens = tok["ffn128"].encode(r["text"], add_special_tokens=False).ids
            head = fingerprint(tokens[:256])
            if len(tokens) < end or head in heads:
                continue
            if tok["dense"].encode(r["text"], add_special_tokens=False).ids[:end] != tokens[:end]:
                raise ValueError("Tokenizers differ on the new matched workload")
            prefixes.append(tokens[:length])
            suffixes.append(tokens[length:end])
            records.append({"id":r["id"], "first_256_sha256":head, "prefix_sha256":fingerprint(prefixes[-1]),
                            "suffix_sha256":fingerprint(suffixes[-1])})
            used.add(r["id"])
            heads.add(head)
            if len(prefixes) == BATCH:
                break
        if len(prefixes) != BATCH:
            raise ValueError("Need two distinct native untimed documents per batch")
        inputs[name] = prefixes, suffixes
        cases[name] = {"corpus":str(path), "sha256":sha(path), "tokens_per_row":length, "rows":records}
    files = [Path(__file__), b1.LOCK, b1.OUT, prior_inputs.LOCK, Path("src/drydistill/compact_olmo3_b2.py"),
             Path("src/drydistill/compact_decode_norm_batch.py"), Path("src/drydistill/olmo_decode.py"),
             *token_paths.values()]
    lock = runtime.seal(LOCK, {
        "source_sha256": {str(p):sha(p) for p in files}, "checkpoints":source["checkpoints"],
        "cases":cases, "selection_namespace":NAMESPACE, "batch":BATCH, "decode_steps":STEPS,
        "context_cache":CONTEXT, "orders":[list(o) for o in ORDERS], "roles":list(ROLES), "modes":list(MODES),
        "precision": "Reference native FFN128 B2. Both tracks must match 65 full BF16 logit vectors and 64 free "
                     "greedy IDs per row on each batch, plus all first real step Q/K normalized tensors. "
                     "Report every failed mode and rank exactness from actual first-step inputs.",
        "selection": "Try the B2 port of short-rank plus paired prefill, then keep separate per-side rank "
                     "reductions with paired prefill, and finally use the existing per-side prefill restoration. "
                     "Only the first mode that passes both batches enters timing.",
        "timing": "All arms use the original Olmo3 Flash B2 loop, layered RoPE, full decode CUDA graph and "
                  "separate per-row slots. The two same-weight student graphs share cache storage sequentially "
                  "and overwrite each request at offset zero. Dense retains an equally sized dedicated cache. "
                  "Fixed synchronized 64-step host API. Twelve balanced rotations after one warm round.",
        "primary": "Whole-request wall-median comparison and paired 95% intervals, report other workloads as "
                   "untested. Require upper endpoint <= +5% vs dense for each measured batch.",
    })
    return lock, inputs


def sequence_tensors(prefixes, suffixes, device):
    length = len(prefixes[0])
    ids = torch.tensor(suffixes, device=device).T.contiguous().unsqueeze(-1)
    positions = torch.arange(length, length + STEPS, device=device, dtype=torch.int32)
    positions = positions[:, None].expand(-1, BATCH).contiguous()
    return ids, positions


def readout(decoder, scope, prefixes, suffixes):
    ids, positions = sequence_tensors(prefixes, suffixes, decoder.device)
    with scope():
        logits = [decoder.prefill(prefixes, range(BATCH))]
    for token, position in zip(ids, positions, strict=True):
        decoder.replay(token, position)
        logits.append(decoder.logits.clone())
    forced = torch.stack(logits)
    if not bool(torch.isfinite(forced).all()):
        raise ValueError("Non-finite BF16 runtime output")
    with scope():
        greedy = [decoder.prefill(prefixes, range(BATCH)).argmax(-1)]
    for position in positions[:-1]:
        decoder.replay(greedy[-1][:, None], position)
        greedy.append(decoder.output.clone())
    return forced.cpu(), torch.stack(greedy).T.tolist()


def hidden_states(model, decoder, prefixes, suffixes):
    ids, positions = sequence_tensors(prefixes, suffixes, decoder.device)
    decoder.prefill(prefixes, range(BATCH))
    retained = {}

    def save(i):
        def record(_module, args):
            retained[i] = args[0].clone()
        return record

    with ExitStack() as scope:
        for i, layer in enumerate(model.model.layers):
            handle = layer.self_attn.q_proj.register_forward_pre_hook(save(i))
            scope.callback(handle.remove)
        decoder.forward(ids[0], decoder.slots, positions[0])
    if len(retained) != len(model.model.layers):
        raise ValueError("Incomplete actual first-step Q/K inputs")
    return retained


def local_precision(engine, hidden):
    layers = []
    for i, pair in enumerate(engine.pairs):
        x = hidden[i]
        reference = pair.direct(x)
        trial = pair.normalized(x)
        flags = [bitwise(a, b) for a, b in zip(reference, trial, strict=True)]
        raw = []
        if pair.short_rank:
            thin = tuple(torch.nn.functional.linear(x, w) for w in pair.weights)
            sq, rank = pair.short_terms(x, thin, tuple(v.shape[-1] for v in thin))
            raw = [sq.view(torch.int32).equal(x.float().square().view(torch.int32))]
            raw.extend(a.view(torch.int32).equal(b[..., n:].float().square().sum(-1).view(torch.int32))
                       for a, b, n in zip(rank, thin, pair.active, strict=True))
        layers.append({"layer":i+1, "normalized":flags, "fp32_short":raw})
    return layers


def compare(native, fast):
    a, free_native = native
    b, free_fast = fast
    bits = a.contiguous().view(torch.int16) == b.contiguous().view(torch.int16)
    equal = bits.all(dim=-1)
    return {
        "position_by_row_exact": equal.tolist(),
        "exact_vectors": int(equal.sum()), "max_abs_logit": float((a.float() - b.float()).abs().max()),
        "native_logits_sha256": byte_sha(a), "optimized_logits_sha256": byte_sha(b),
        "native_free_ids":free_native, "optimized_free_ids":free_fast,
        "same_free_id_count":sum(a == b for row_a,row_b in zip(free_native,free_fast,strict=True)
                                 for a,b in zip(row_a,row_b,strict=True)),
        "exact":bool(equal.all()) and free_native == free_fast,
    }


def measure(decoder, scope, prefixes, suffixes):
    device = decoder.device
    positions = [len(prefix) for prefix in prefixes]
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    begin, middle, end = (torch.cuda.Event(enable_timing=True) for _ in range(3))
    started = perf_counter()
    begin.record()
    with scope():
        first = decoder.prefill(prefixes, range(BATCH)).argmax(-1)
    middle.record()
    first.tolist()
    first_done = perf_counter()
    for ids in zip(*suffixes, strict=True):
        decoder.step(ids, positions)
        positions = [pos + 1 for pos in positions]
    end.record()
    end.synchronize()
    finished = perf_counter()
    elapsed = (finished - started) * 1000
    return {
        "first_token_ms":(first_done - started) * 1000,
        "first_token_cuda_ms":begin.elapsed_time(middle),
        "decode_wall_ms_per_step":(finished - first_done) * 1000 / STEPS,
        "decode_cuda_ms_per_step":middle.elapsed_time(end) / STEPS,
        "request_ms":elapsed, "request_cuda_ms":begin.elapsed_time(end),
        "batch_output_per_second":1000 * BATCH * STEPS / elapsed,
        "peak_allocated_gib":torch.cuda.max_memory_allocated(device) / 2**30,
    }


@torch.inference_mode()
def run(device):
    if OUT.exists():
        raise FileExistsError(OUT)
    lock, inputs = freeze()
    torch.cuda.set_device(device)
    torch.use_deterministic_algorithms(True)
    if torch.cuda.mem_get_info(device)[0] < 30 * 1024**3:
        raise RuntimeError("Waiting for at least 30 GiB on the shared GPU would be necessary")
    output = {"protocol_sha256":sha(LOCK), "gpu_start":gpu_snapshot(device), "tested":{}, "orders":[]}
    student = loader.verified_model(lock, "ffn128", device)
    native = Olmo3B2Decoder(student, CONTEXT)
    cached = {name: {"states":hidden_states(student, native, prefix, suffix),
                     "raw":readout(native, nullcontext, prefix, suffix)}
              for name, (prefix, suffix) in inputs.items()}
    output["shared_student_kv_bytes"] = sum(t.numel() * t.element_size() for t in native.cache)
    legacy = CompactPrefillRows(student)
    candidate = None
    for mode in MODES:
        grouped = mode == MODES[0]
        paired_prefill = mode != MODES[-1]
        engine = CompactOlmo3B2Pairs(student, short_rank=grouped, paired_prefill=paired_prefill)
        scope = engine.active if paired_prefill else legacy.active
        graph = Olmo3B2Decoder(student, CONTEXT, runtime=engine, shared_cache=native.cache)
        tested = {}
        for name, (prefix, suffix) in inputs.items():
            first = local_precision(engine, cached[name]["states"])
            proposed = readout(graph, scope, prefix, suffix)
            parity = compare(cached[name]["raw"], proposed)
            gate = parity["exact"] and all(all(r["normalized"]) and all(r["fp32_short"]) for r in first)
            tested[name] = {"local":first, "end_to_end":parity, "precision_gate":gate}
            print("B2 exact", mode, name, parity["exact_vectors"], parity["same_free_id_count"], gate, flush=True)
        output["tested"][mode] = tested
        write_json(OUT, output)
        if all(record["precision_gate"] for record in tested.values()):
            candidate = graph, scope
            output["selected_mode"] = mode
            break
        del graph, engine, scope
        gc.collect()
        torch.cuda.empty_cache()
    if candidate is None:
        output.update(selected_mode=None, precision_gate=False, gpu_final=gpu_snapshot(device))
        write_json(OUT, output)
        return

    output["precision_gate"] = True
    del cached
    gc.collect()
    torch.cuda.empty_cache()
    if torch.cuda.mem_get_info(device)[0] < 15 * 1024**3:
        raise RuntimeError("Shared occupancy increased before full dense graph")
    dense_model = loader.verified_model(lock, "dense", device)
    dense = Olmo3B2Decoder(dense_model, CONTEXT)
    output["dense_kv_bytes"] = sum(t.numel() * t.element_size() for t in dense.cache)
    arms = {"dense":(dense,nullcontext), "native_ffn128":(native,nullcontext),
            "optimized_ffn128":candidate}
    output["cases"] = {name:{"raw_rounds":[]} for name in inputs}
    for i, order in enumerate((ROLES[::-1], *ORDERS)):
        cohorts = tuple(inputs) if i % 2 else tuple(reversed(inputs))
        if i:
            output["orders"].append(list(order))
        for name in cohorts:
            prefix, suffix = inputs[name]
            row = {role:measure(*arms[role], prefix, suffix) for role in order}
            if i:
                output["cases"][name]["raw_rounds"].append(row)
        if i:
            print("B2 paired", i, {n:{r:round(v["request_ms"],2) for r,v in c["raw_rounds"][-1].items()}
                                   for n,c in output["cases"].items()}, flush=True)
            write_json(OUT, output)
    fields = (*stats.TIMING_FIELDS, "batch_output_per_second", "peak_allocated_gib")
    for case in output["cases"].values():
        case["timing"] = stats.estimate(case["raw_rounds"], fields, ROLES)
        case["near_dense"] = case["timing"]["request_ms"]["paired_vs"]["dense"]["paired_95_percent"][1] <= 5
    output["near_dense_both"] = all(case["near_dense"] for case in output["cases"].values())
    output["gpu_final"] = gpu_snapshot(device)
    write_json(OUT, output)
    print("complete", sha(OUT), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze","run"))
    parser.add_argument("--device", default="cuda:3")
    args = parser.parse_args()
    torch.set_num_threads(4)
    if args.stage == "freeze":
        plan, _ = freeze()
        print(sha(LOCK), plan["cases"])
    elif os.environ.get("CUBLAS_WORKSPACE_CONFIG") == ":4096:8":
        run(torch.device(args.device))
    else:
        raise ValueError("Use the established deterministic workspace")
