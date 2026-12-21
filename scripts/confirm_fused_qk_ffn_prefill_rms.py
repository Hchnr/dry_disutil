"""Profile and independently confirm exact OLMo 3 compact prefill RMS writeback."""

import argparse
import os
from contextlib import ExitStack, nullcontext
from hashlib import sha256
from itertools import permutations
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F
from bench_olmo2_decode_fusion import bitwise
from bench_olmo_bpe_native import gpu_snapshot
from profile_olmo2_compact_decode import Spans
from tokenizers import Tokenizer

from drydistill.compact_olmo3_decode_norm import CompactOlmo3Decoder
from drydistill.compact_olmo3_prefill_norm import CompactOlmo3PrefillNormPairs
from drydistill.compact_olmo3_short_rank import CompactOlmo3ShortRankPairs
from drydistill.compact_projection_prefill import CompactPrefillRows, _restore_rows
from drydistill.eval_data import read_jsonl
from scripts import bench_fused_qk_ffn_compact_norm as decode
from scripts import bench_fused_qk_ffn_native as native
from scripts import bench_fused_qk_ffn_short_rank as rank
from scripts import confirm_fused_qk_ffn_prefill_norm as combo
from scripts import confirm_fused_qk_ffn_short_rank as prior
from scripts.confirm_olmo2_decode_norm import fingerprint, old_ids
from scripts.ifeval_run import sha, verify, write_json
from scripts.math_code_readiness import read_json

ROOT = rank.FOLDER.parent / "math_delta_path_qk_ffn_prefill_rms"
LOCK, OUT = ROOT / "protocol.json", ROOT / "result.json"
PRIOR_SHA = "d431ed2a52c2472e2e1b6cd5fb6a727f7027f694f29933785a01947cbdc95e00"
NAMESPACE = "drydistill/olmo3-ffn128-prefill-rms-confirm/v1/"
LENGTHS = {"c4": 704, "pg19": 816}
ROLES = ("dense", "old_prefill", "paired_prefill")
ORDERS = list(permutations(ROLES)) * 2 + [ROLES, ROLES[::-1], ROLES[1:] + ROLES[:1], (ROLES[1:] + ROLES[:1])[::-1]]
PROFILE_LAYERS = (0, 15, 31)
PROFILE_REPLAYS = 8
DIAGNOSTIC_ROUNDS = 8


def freeze():
    parent, diagnostic = prior.freeze()
    verify(prior.OUT, PRIOR_SHA)
    old = read_json(prior.OUT)
    if old["protocol_sha256"] != sha(prior.LOCK) or not old["precision_gate"]:
        raise ValueError("Expected the sealed exact short-rank independent run")
    ids = set(old_ids(parent))
    heads = set(parent["excluded_first_256_sha256"])
    heads.update(case["first_256_sha256"] for case in parent["cases"].values())
    token_paths = {r: native.PATHS[r] / "tokenizer.json" for r in ("ffn128", "dense")}
    tok = {r: Tokenizer.from_file(str(p)) for r, p in token_paths.items()}
    cases, independent = {}, {}
    for name, length in LENGTHS.items():
        source = native.CORPUS[name][0]
        end = length + parent["decode_steps"]
        if end > parent["context_cache"]:
            raise ValueError("Request exceeds the original cache")
        rows = sorted(read_jsonl(source), key=lambda r: sha256((NAMESPACE + name + "/" + r["id"]).encode()).digest())
        for row in rows:
            if row["id"] in ids:
                continue
            tokens = tok["ffn128"].encode(row["text"], add_special_tokens=False).ids
            first = fingerprint(tokens[:256])
            if len(tokens) < end or first in heads:
                continue
            if tok["dense"].encode(row["text"], add_special_tokens=False).ids[:end] != tokens[:end]:
                raise ValueError("Native tokenizers differ")
            prefix, suffix = tokens[:length], tokens[length:end]
            independent[name] = (prefix, suffix)
            cases[name] = {"id": row["id"], "data": str(source), "data_sha256": sha(source), "tokens": length,
                           "prefix": fingerprint(prefix), "first_256_sha256": first, "suffix": fingerprint(suffix)}
            break
        if name not in cases:
            raise ValueError(f"No new native timing request for {name}")
    files = [Path(__file__), prior.LOCK, prior.OUT, Path("src/drydistill/compact_olmo3_prefill_norm.py"),
             Path("src/drydistill/compact_decode_norm_batch.py"), *token_paths.values()]
    lock = native.seal(LOCK, {
        "source_sha256": {str(p): sha(p) for p in files}, "checkpoints": parent["checkpoints"],
        "excluded_document_ids": sorted(ids), "excluded_first_256_sha256": sorted(heads), "selection": NAMESPACE,
        "diagnostic_cases": parent["cases"], "independent_cases": cases, "batch": parent["batch"],
        "context_cache": parent["context_cache"], "decode_steps": parent["decode_steps"],
        "profile_layers_zero_based": list(PROFILE_LAYERS), "profile_replays": PROFILE_REPLAYS,
        "diagnostic_first_token_rounds": DIAGNOSTIC_ROUNDS, "independent_order": [list(v) for v in ORDERS],
        "precision": "For both phases and both prefixes require every real full-prefill normalized Q/K tensor at "
                     "all 32 layers to match bitwise, all 65 fixed complete BF16 logits and all 64 free IDs.",
        "profile": "Capture the current row restoration plus native norm on same real Q/K layer inputs with CUDA "
                   "external events. Split GEMM, rank sum, diagonal multiply, energy slot, inverse scatter and "
                   "normalization. Verify captured output equals the current path. Separate from full request timing.",
        "timing": "After diagnostic exactness run fixed eight alternating first-token pairs. New independent phase "
                  "also requires exactness, then 16 fixed whole-request pairs on dense/old prefill/new prefill, "
                  "same short-rank student graph and 64 fixed tail. Track wall and CUDA first-token, decode and request.",
        "independent_request_wall_upper_percent": 5.0,
    })
    return lock, diagnostic, independent, old


def sampled_prefills(model, decoder, scope, prefix):
    states = {}

    def save(index):
        def capture(_module, args):
            states[index] = args[0].clone()
        return capture

    with ExitStack() as clean:
        for i in PROFILE_LAYERS:
            module = model.model.layers[i].self_attn.q_proj
            clean.callback(module.register_forward_pre_hook(save(i)).remove)
        with scope():
            decoder.prefill([prefix], [0])
    return states


def stage_graph(pair, norms, hidden):
    spans = Spans(hidden.device)

    def regions():
        with spans.mark("hidden_square"):
            square = hidden.float().square()
        outputs = []
        for side, old, norm in zip(("q", "k"), (pair.query, pair.key), norms, strict=True):
            module = old.module
            with spans.mark(side + "_bf16_gemm"):
                thin = F.linear(hidden, module.weight[:-1])
            with spans.mark(side + "_fp32_rank"):
                lowrank = thin[..., old.active:].float().square().sum(-1)
            with spans.mark(side + "_fp32_diagonal"):
                diagonal = square @ old.diagonal
            with spans.mark(side + "_bf16_slot"):
                energy_slot = (lowrank + diagonal).sqrt().to(thin.dtype)
            with spans.mark(side + "_inverse_restore"):
                width = module.out_features
                rows = hidden.shape[1]
                projected = thin.new_empty((1, rows, width))
                _restore_rows[(rows * width // 512,)](
                    thin, old.inverse, energy_slot, projected, rows, thin.shape[-1],
                    module.energy_slot, width, True, 512,
                )
            with spans.mark(side + "_native_rms"):
                outputs.append(norm(projected))
        return outputs

    device = hidden.device
    square = hidden.float().square()
    old_outputs = [norm(restore.forward(hidden, square))
                   for norm, restore in zip(norms, (pair.query, pair.key), strict=True)]
    current = torch.cuda.current_stream(device)
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(current)
    with torch.cuda.stream(stream):
        for _ in range(3):
            regions()
    current.wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        captured = regions()
    rows = []
    for _ in range(PROFILE_REPLAYS):
        graph.replay()
        torch.cuda.synchronize(device)
        values = spans.durations()
        rows.append({key: val * 1000 for key, val in values.items()})
    if not all(bitwise(a, b) for a, b in zip(old_outputs, captured, strict=True)):
        raise ValueError("The traced prefill Q/K operators differ from the untouched reference")
    return {"median_us": {k: float(np.median([row[k] for row in rows])) for k in rows[0]}, "raw_us": rows}


def projection_gate(model, decoder, scope, proposed, prefix):
    expected, evidence = {}, {}

    def prepare(index):
        def before(_module, args):
            expected[index] = proposed.pairs[index].normalized(args[0])
        return before

    def check(index, side):
        def after(_module, _args, actual):
            predicted = expected[index][side]
            record = {"bitwise": bitwise(actual, predicted), "shape": list(actual.shape),
                      "max_abs": float((actual.float() - predicted.float()).abs().max())}
            evidence[f"{index+1}_{'q' if side == 0 else 'k'}"] = record
            if side == 1:
                del expected[index]
        return after

    with ExitStack() as clean:
        for i, layer in enumerate(model.model.layers):
            attention = layer.self_attn
            clean.callback(attention.q_proj.register_forward_pre_hook(prepare(i)).remove)
            clean.callback(attention.q_norm.register_forward_hook(check(i, 0)).remove)
            clean.callback(attention.k_norm.register_forward_hook(check(i, 1)).remove)
        with scope():
            decoder.prefill([prefix], [0])
    return evidence


def gate(model, decoder, old, proposed, prefix, suffix):
    projection = projection_gate(model, decoder, old.active, proposed, prefix)
    reference = combo.write_checks(decoder, prefix, suffix, old.active)
    candidate = combo.write_checks(decoder, prefix, suffix, proposed.active)
    graph = combo.compare(reference, candidate)
    exact = (len(projection) == len(model.model.layers) * 2 and
             all(x["bitwise"] for x in projection.values()) and graph["exact"])
    return {"precision_gate": exact, "projection": projection, "graph": graph}


def first_token(decoder, scope, prefix):
    torch.cuda.synchronize(decoder.device)
    begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    with scope():
        start = perf_counter()
        begin.record()
        first = decoder.prefill([prefix], [0]).argmax(-1)
        end.record()
        first.item()
        elapsed = 1000 * (perf_counter() - start)
    return {"first_token_ms": elapsed, "first_token_cuda_ms": begin.elapsed_time(end)}


@torch.inference_mode()
def run(device):
    if OUT.exists():
        raise FileExistsError(OUT)
    lock, diagnostic, independent, prior_result = freeze()
    torch.cuda.set_device(device)
    torch.use_deterministic_algorithms(True)
    if torch.cuda.mem_get_info(device)[0] < 30 * 1024**3:
        raise RuntimeError("Need 30 GiB free for both model graphs")
    output = {"protocol_sha256": sha(LOCK), "gpu_start": gpu_snapshot(device),
              "diagnostic": {}, "independent": {}, "orders": []}
    model = decode.verified_model(lock, "ffn128", device)
    student = CompactOlmo3Decoder(model, lock["context_cache"], runtime=CompactOlmo3ShortRankPairs(model))
    old = CompactPrefillRows(model)
    proposed = CompactOlmo3PrefillNormPairs(model)
    output["prefill_tables_bytes"] = proposed.resident_extra_bytes
    for name, (prefix, suffix) in diagnostic.items():
        states = sampled_prefills(model, student, old.active, prefix)
        measured = {}
        for i, hidden in states.items():
            attention = model.model.layers[i].self_attn
            measured[str(i + 1)] = stage_graph(old.pairs[i], (attention.q_norm, attention.k_norm), hidden)
        output["diagnostic"][name] = {"old_stage_ms": measured}
        write_json(OUT, output)
        evidence = gate(model, student, old, proposed, prefix, suffix)
        archived = prior_result["cases"][name]["graph"]
        same_archive = (evidence["graph"]["a_logits_sha256"] == archived["b_logits_sha256"]
                        and evidence["graph"]["free_a"] == archived["free_b"])
        evidence["matches_archive"] = same_archive
        evidence["precision_gate"] &= same_archive
        output["diagnostic"][name].update(evidence)
        print("diagnostic stage profile and precision", name, sum(evidence["graph"]["position_bitwise"]),
              evidence["precision_gate"], flush=True)
        write_json(OUT, output)
    if not all(case["precision_gate"] for case in output["diagnostic"].values()):
        output.update(passed=False, stopped_at="diagnostic_precision", gpu_final=gpu_snapshot(device))
        write_json(OUT, output)
        return

    prefill_scopes = {"old_prefill": old.active, "paired_prefill": proposed.active}
    for name, (prefix, _) in diagnostic.items():
        trials = []
        for i in range(DIAGNOSTIC_ROUNDS):
            order = tuple(prefill_scopes) if i % 2 == 0 else tuple(reversed(prefill_scopes))
            trials.append({key: first_token(student, prefill_scopes[key], prefix) for key in order})
        output["diagnostic"][name].update(
            first_token_trials=trials,
            first_token=rank.estimate(trials, ("first_token_ms", "first_token_cuda_ms"), tuple(prefill_scopes)),
        )
    print("diagnostic timing complete", flush=True)
    write_json(OUT, output)

    for name, (prefix, suffix) in independent.items():
        evidence = gate(model, student, old, proposed, prefix, suffix)
        output["independent"][name] = {"raw_rounds": [], **evidence}
        print("independent precision", name, sum(evidence["graph"]["position_bitwise"]),
              evidence["precision_gate"], flush=True)
        write_json(OUT, output)
    if not all(case["precision_gate"] for case in output["independent"].values()):
        output.update(passed=False, stopped_at="independent_precision", gpu_final=gpu_snapshot(device))
        write_json(OUT, output)
        return

    torch.cuda.empty_cache()
    if torch.cuda.mem_get_info(device)[0] < 15 * 1024**3:
        raise RuntimeError("Shared occupancy increased before dense placement")
    dense = CompactOlmo3Decoder(decode.verified_model(lock, "dense", device), lock["context_cache"])
    arms = {"dense": (dense, nullcontext), "old_prefill": (student, old.active),
            "paired_prefill": (student, proposed.active)}
    for i, roles in enumerate([list(ROLES[::-1]), *lock["independent_order"]]):
        cohort_order = tuple(independent) if i % 2 else tuple(reversed(independent))
        for name in cohort_order:
            prefix, suffix = independent[name]
            times = {}
            for role in roles:
                decoder_, scope = arms[role]
                with scope():
                    times[role] = native.measure(decoder_, prefix, suffix)
            if i:
                output["independent"][name]["raw_rounds"].append(times)
        if i:
            output["orders"].append(roles)
            print("round", i, {n: {r: round(t["request_ms"], 2) for r, t in case["raw_rounds"][-1].items()}
                               for n, case in output["independent"].items()}, flush=True)
            write_json(OUT, output)
    for case in output["independent"].values():
        case["timing"] = rank.estimate(case["raw_rounds"], rank.TIMING_FIELDS, ROLES)
        upper = case["timing"]["request_ms"]["paired_vs"]["dense"]["paired_95_percent"][1]
        case["near_dense"] = upper <= lock["independent_request_wall_upper_percent"]
    output["passed"] = all(r["near_dense"] for r in output["independent"].values())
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
        metadata, _, _, _ = freeze()
        print(sha(LOCK), metadata["independent_cases"])
    elif os.environ.get("CUBLAS_WORKSPACE_CONFIG") == ":4096:8":
        run(torch.device(args.device))
    else:
        raise ValueError("Use the established deterministic workspaces")
