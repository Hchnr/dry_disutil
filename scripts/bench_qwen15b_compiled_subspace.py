"""Test a no-new-weight exact vocabulary graph and fixed B1 native-cache decode graph."""

import argparse
import gc
import os
import statistics
import time
from hashlib import sha256 as digest
from pathlib import Path

import torch
import transformers
from bench_olmo_bpe_native import gpu_snapshot
from bench_qwen15b_ffn_uniform_native import token_digest
from bench_qwen15b_vocab_runtime import interval
from compression_nll import load_checkpoint
from safetensors import safe_open
from score_qwen15b_tied_tail import EMBED, hash_weight, read
from tokenizers import Tokenizer
from torch import nn
from torch.nn.functional import linear

from drydistill.eval_data import read_jsonl, sha256
from drydistill.eval_run import save
from drydistill.qwen_tied_tail import LogicalInput, LogicalOutput
from drydistill.qwen_vocab_subspace import restore_subspace_vocabulary
from drydistill.qwen_vocab_subspace_runtime import (CapturedDynamicDecode, CapturedLastOnlyOutput, LastOnlySubspaceOutput,
                                                     SingleTokenSubspaceInput, without_eos)

STUDY = Path("reports/query_compact/qwen15b_ffn_layer2_factorial")
EXACT = STUDY.with_name("qwen15b_full_vocab_dedup")
PRIOR = STUDY.with_name("qwen15b_multilingual_ffn") / "native_runtime/protocol.json"
REPORT = STUDY.with_name("qwen15b_ffn_layer2_factorial_runtime")
DATA = Path("data/opus100_envelope_validation/manifest.json")
ARMS = ("teacher", "same_body_exact_vocabulary", "native_subspace", "compiled_vocabulary", "captured_decode")
PAIRS = ((ARMS[1], ARMS[0]), (ARMS[2], ARMS[1]), (ARMS[3], ARMS[2]), (ARMS[4], ARMS[2]),
         (ARMS[3], ARMS[1]), (ARMS[4], ARMS[1]), (ARMS[3], ARMS[0]), (ARMS[4], ARMS[0]))
CONTEXTS, GENERATED, WARMUPS, ROUNDS = (64, 320), 32, 2, 12
STATS = ("ttft_ms", "decode_ms_per_token", "wall_ms", "ttft_cuda_ms", "decode_cuda_ms_per_token", "cuda_ms",
         "request_peak_extra_bytes")


def freeze(args):
    p, b, q = (STUDY / name for name in ("plan.json", "construction.json", "general_quality/quality_gate_decisions.json"))
    plan, build, quality = map(read, (p, b, q))
    dictionary = read(EXACT / "construction.json")
    if build["plan_sha256"] != sha256(p) or quality["other_layers"]["qualification"] != "pass":
        raise ValueError("Expected final 37-swap native B1 weight")
    target = Path(plan["work"]) / "other_layers"
    source = Path(plan["teacher"])
    source_vocab = Path(dictionary["model_path"])
    cases, tokens = {}, {}
    tok = Tokenizer.from_file(str(source / "tokenizer.json"))
    mapping = read(target / "mapping.json")
    lookup = mapping["tail_to_prototype"]
    old = read(PRIOR)["documents"]
    for code in ("en", "ru"):
        spec = read(DATA)["cohorts"][code]
        file = Path(spec["path"])
        if sha256(file) != spec["sha256"]:
            raise ValueError("Changed source OPUS raw text")
        docs = sorted(read_jsonl(file), key=lambda row: digest(f"qwen-ffn37-runtime-v1/{row['id']}".encode()).digest())
        for row in docs:
            if row["id"] == old[code]["id"]:
                continue
            seq = tok.encode(row["text"], add_special_tokens=False).ids
            if len(seq) >= max(CONTEXTS) + GENERATED:
                tokens[code] = seq[:max(CONTEXTS) + GENERATED]
                cases[code] = {"file": str(file), "sha256": spec["sha256"], "id": row["id"],
                               "previous_id_excluded": old[code]["id"],
                               "all_measured_tokens_sha256": token_digest(tokens[code]), "contexts": {
                     str(n): {"prefix": token_digest(seq[:n]), "suffix": token_digest(seq[n:n + GENERATED - 1]),
                              "low_rank_ids_in_whole_request": sum(lookup[x] >= mapping["physical_size"]
                                                                   for x in seq[:n + GENERATED - 1])}
                             for n in CONTEXTS}}
                break
        if code not in tokens:
            raise ValueError("Could not preserve both real B1 prefix sizes on fresh text")
    # This also checks the B1 low-rank input branch when the real text contains
    # none of those IDs. Use spaced indices among actual encodable candidates.
    compressed = [i for i in range(151665) if lookup[i] >= mapping["physical_size"]]
    probe = [compressed[len(compressed) * i // 8] for i in range(8)]
    code_paths = (Path(__file__), Path("src/drydistill/qwen_vocab_subspace_runtime.py"),
                  Path("src/drydistill/qwen_vocab_subspace.py"), Path("src/drydistill/qwen_tied_tail.py"))
    return {"device": args.device, "final_subspace": str(target), "teacher": str(source),
            "exact_vocabulary_checkpoint": str(source_vocab), "source_exact_weights": {
                "model.safetensors": dictionary["model_sha256"], "mapping.json": dictionary["mapping_sha256"]},
            "frozen_subspace_files": build["files"]["other_layers"], "frozen_teacher_files": plan["teacher_files"],
            "parameters": {"teacher": 1543714304, "same_body_exact_vocabulary": 1532183552, "subspace": 1519797248},
            "references": {str(f): sha256(f) for f in (p, b, q, PRIOR, DATA, EXACT / "construction.json", *code_paths)},
            "cases": cases, "diagnostic_encoded_lowrank_ids": probe,
            "configuration": {"batch": 1, "dtype": "bfloat16", "steps": GENERATED, "warmups": WARMUPS,
                "measured_rounds": ROUNDS, "arithmetic": "unaltered native GEMMs and BF16 Rounding; original DynamicCache shapes",
                "precision": "preserve all 151936 logits byte-for-byte for forced traces and all original greedy IDs",
                "mask": "unpadded B1 native no-mask path, with explicit all-ones replay checked separately",
                "timing": "TTFT includes first token host copy; remaining fixed-input predictions returned as a device-buffered batch",
                "request_gate": "every candidate result bit-exact, performance reported only when complete",
                "cublas_workspace": ":4096:8", "deterministic_algorithms": True},
            "bootstrap": {"replicates": 10000, "seed": 20261219}}, tokens


def bytes_(tensors):
    return sum({v.untyped_storage().data_ptr(): v.untyped_storage().nbytes() for v in tensors}.values())


def row_storage(model):
    return bytes_(model.parameters()), bytes_([*model.parameters(), *model.buffers()])


def load(plan, device):
    source, slim, exact = (Path(plan[key]) for key in ("teacher", "final_subspace", "exact_vocabulary_checkpoint"))
    for folder, records in ((source, plan["frozen_teacher_files"]), (slim, plan["frozen_subspace_files"]),
                            (exact, plan["source_exact_weights"])):
        if any(hash_weight(folder / k) != v for k, v in records.items()):
            raise ValueError("A pinned physical weight or logical dictionary changed")
    teacher = load_checkpoint(source, device)
    # Load the identical reduced-body checkpoint and point only its two tied
    # vocabulary modules at the previous exact BF16 prototype dictionary.
    body = load_checkpoint(slim, device)
    with safe_open(exact / "model.safetensors", framework="pt", device="cpu") as file:
        exact_weight = nn.Parameter(file.get_tensor(EMBED).to(device), requires_grad=False)
    info = read(exact / "mapping.json")
    dictionary = torch.tensor(info["tail_to_prototype"], dtype=torch.long, device=device)
    body.set_input_embeddings(LogicalInput(exact_weight, dictionary))
    body.set_output_embeddings(LogicalOutput(exact_weight, dictionary))
    body.config.vocab_size = body.model.vocab_size = body.vocab_size = len(dictionary)
    student = restore_subspace_vocabulary(load_checkpoint(slim, device), slim)
    for arm, model in zip(("teacher", "same_body_exact_vocabulary", "subspace"), (teacher, body, student), strict=True):
        if (model.dtype != torch.bfloat16 or model.config._attn_implementation != "sdpa"
                or sum(p.numel() for p in model.parameters()) != plan["parameters"][arm] or model.config.vocab_size != 151936):
            raise ValueError("Wrong physical BF16 model")
    return teacher, body, student


def wall_token_trace(model, prefix, forced, masks=False):
    eos = model.config.eos_token_id
    trace, ids, cache = [], [], None
    for i in range(GENERATED):
        token = prefix if not i else (ids[-1] if forced is None else forced[i - 1])
        config = {"attention_mask": prefix.new_ones((1, prefix.size(1) + i))} if masks else {}
        out = model(input_ids=token, logits_to_keep=1, use_cache=True, past_key_values=cache, **config)
        cache = out.past_key_values
        trace.append(out.logits)
        ids.append(without_eos(out.logits, eos))
    return torch.stack(trace), torch.stack(ids), cache


def graph_trace(node, model, prefix, forced):
    prefill = model(input_ids=prefix, logits_to_keep=1, use_cache=True)
    first = without_eos(prefill.logits, model.config.eos_token_id)
    output, ids = node.replay(prefill, first, forced)
    return torch.cat((prefill.logits.unsqueeze(0), output)), torch.cat((first.unsqueeze(0), ids)), node.final_cache


def parity(native, other):
    a, ids, cache = native
    b, new_ids, other_cache = other
    if a.shape != b.shape or a.dtype != b.dtype or a.dtype != torch.bfloat16:
        raise ValueError("The original BF16 logits must include the whole logical vocabulary")
    equal = (a.view(torch.int16) == b.view(torch.int16)).flatten(1).all(1)
    delta = a.float() - b.float()
    cache_pairs = zip(cache.layers, other_cache.layers, strict=True)
    cache_match = [all(u.view(torch.int16).equal(v.view(torch.int16)) for u,v in zip((x.keys, x.values), (y.keys, y.values)))
                   for x, y in cache_pairs]
    return {"positions": equal.numel(), "bitwise_positions": int(equal.sum()), "mismatched_positions": (~equal).nonzero().flatten().tolist(),
            "maximum_absolute_difference": float(delta.abs().max()),
            "relative_l2": float(delta.norm() / a.float().norm()), "same_ids": bool(ids.equal(new_ids)),
            "native_ids": ids.flatten().tolist(), "optimized_ids": new_ids.flatten().tolist(),
            "same_final_cache_layers": sum(cache_match), "total_cache_layers": len(cache_match)}


def measure(model, prefix, forced, graph, device):
    eos = model.config.eos_token_id
    start, first_event, finish = (torch.cuda.Event(enable_timing=True) for _ in range(3))
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    memory = torch.cuda.memory_allocated(device)
    begin = time.perf_counter()
    start.record()
    result = model(input_ids=prefix, use_cache=True, logits_to_keep=1)
    first = without_eos(result.logits, eos)
    first_event.record()
    first_id = first.item()
    first_ready = time.perf_counter()
    if graph is not None:
        _, generated = graph.replay(result, first, forced)
    else:
        ids = []
        cache = result.past_key_values
        for token in forced:
            result = model(input_ids=token, use_cache=True, logits_to_keep=1, past_key_values=cache)
            cache = result.past_key_values
            ids.append(without_eos(result.logits, eos))
        generated = torch.stack(ids)
    finish.record()
    received = generated.flatten().tolist()
    done = time.perf_counter()
    return {"ttft_ms": (first_ready - begin)*1000, "decode_ms_per_token": (done - first_ready)*1000/len(forced),
            "wall_ms": (done - begin)*1000, "ttft_cuda_ms": start.elapsed_time(first_event),
            "decode_cuda_ms_per_token": first_event.elapsed_time(finish)/len(forced), "cuda_ms": start.elapsed_time(finish),
            "request_peak_extra_bytes": torch.cuda.max_memory_allocated(device) - memory, "ids": [first_id, *received]}


def profile(input_original, fixed_input, head, unified, compiled, probe_ids, actual_hidden, device):
    dense = linear(actual_hidden, head.weight)
    raw = linear(actual_hidden, head.basis)
    approx = linear(raw, head.coefficients)
    arms = {
        "head_native": lambda: head(actual_hidden),
        "head_fused_map": lambda: unified(actual_hidden),
        "head_compiled": lambda: compiled(actual_hidden),
        "dense_gemm": lambda: linear(actual_hidden, head.weight),
        "rank_and_coefficient_gemms": lambda: linear(linear(actual_hidden, head.basis), head.coefficients),
        "native_cat_and_logical_gather": lambda: torch.cat((dense, approx), -1).index_select(-1, head.logical_rows),
        **{f"input_{kind}_{version}": lambda i=idx, v=version: (input_original if v == "native" else fixed_input)(i)
           for kind, idx in probe_ids.items() for version in ("native", "fixed")},
    }
    rows = []
    for i in range(9):
        order = list(arms) if not i % 2 else list(reversed(arms))
        costs = {}
        for arm in order:
            torch.cuda.synchronize(device)
            start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            wall = time.perf_counter()
            start.record()
            for _ in range(16):
                arms[arm]()
            end.record()
            end.synchronize()
            costs[arm] = {"gpu_us": start.elapsed_time(end) * 1000 / 16,
                          "wall_us": (time.perf_counter() - wall) * 1e6 / 16}
        if i > 0:
            rows.append(costs)
    return {"measurements": rows, "medians": {arm: {metric: statistics.median(row[arm][metric] for row in rows)
                                                 for metric in ("gpu_us", "wall_us")} for arm in arms}}


@torch.inference_mode()
def run(args, plan, tokens):
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != plan["configuration"]["cublas_workspace"]:
        raise ValueError("Use the preregistered cuBLAS workspace")
    torch.use_deterministic_algorithms(True)
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    teacher, exact, student = load(plan, device)
    input_original, output_original = student.get_input_embeddings(), student.lm_head
    input_fixed = SingleTokenSubspaceInput(input_original)
    output_fused = LastOnlySubspaceOutput(output_original)
    result = {"plan_sha256": sha256(args.report / "protocol.json"), "torch": torch.__version__,
              "transformers": transformers.__version__, "gpu_start": gpu_snapshot(device), "storage_bytes": {
                  arm: {"parameters": row_storage(model)[0], "including_buffers": row_storage(model)[1]}
                  for arm, model in (("teacher", teacher), ("same_body_exact_vocabulary", exact), ("subspace", student))},
              "cases": []}
    baseline_mem = torch.cuda.memory_allocated(device)
    baseline_reserved = torch.cuda.memory_reserved(device)
    t0 = time.perf_counter()
    output_graph = CapturedLastOnlyOutput(output_fused)
    torch.cuda.synchronize(device)
    result["head_capture"] = {"wall_ms": (time.perf_counter()-t0)*1000,
        "extra_allocated_bytes": torch.cuda.memory_allocated(device)-baseline_mem,
        "extra_reserved_bytes": torch.cuda.memory_reserved(device)-baseline_reserved}
    exact_input = [tokens["en"][0], *plan["diagnostic_encoded_lowrank_ids"]]
    result["input_probe"] = []
    for value in exact_input:
        ids = torch.tensor([[value]], device=device)
        a, b = input_original(ids), input_fixed(ids)
        result["input_probe"].append({"id": value,
          "factor_row": int(input_original.logical_rows[value]) >= input_original.weight.size(0),
          "bitwise": bool(a.view(torch.int16).equal(b.view(torch.int16))),
          "max": float((a.float()-b.float()).abs().max())})
    if not all(row["bitwise"] for row in result["input_probe"]):
        raise ValueError("The fixed single-token embedding changes original BF16 values")
    real = torch.tensor([tokens["en"][:64]], device=device)
    rep = student.model(input_ids=real, use_cache=True).last_hidden_state[:, -1:].contiguous()
    result["isolated"] = profile(input_original, input_fixed, output_original, output_fused, output_graph,
        {"exact": torch.tensor([[exact_input[0]]], device=device),
         "factor": torch.tensor([[exact_input[1]]], device=device)}, rep, device)
    save(args.report / "results.json", result)

    def change(embedding, head):
        student.set_input_embeddings(embedding)
        student.set_output_embeddings(head)

    for n in CONTEXTS:
        example = torch.tensor([tokens["en"][:n]], device=device)
        change(input_fixed, output_fused)
        torch.cuda.synchronize(device)
        allocated, reserved = torch.cuda.memory_allocated(device), torch.cuda.memory_reserved(device)
        before = time.perf_counter()
        graph = CapturedDynamicDecode(student, example, GENERATED - 1)
        torch.cuda.synchronize(device)
        capture = {"compile_wall_ms": 1000*(time.perf_counter()-before),
                   "extra_allocated_bytes": torch.cuda.memory_allocated(device)-allocated,
                   "extra_reserved_bytes": torch.cuda.memory_reserved(device)-reserved}
        for lang, words in tokens.items():
            prefix = torch.tensor([words[:n]], device=device)
            forced = torch.tensor(words[n:n + GENERATED - 1], device=device).reshape(-1, 1, 1)
            change(input_original, output_original)
            native_forced = wall_token_trace(student, prefix, forced)
            native_free = wall_token_trace(student, prefix, None)
            original_mask = wall_token_trace(student, prefix, forced, masks=True)
            change(input_fixed, output_graph)
            proof = {"original_ones_mask": parity(native_forced, original_mask),
                     ARMS[3]: {"forced": parity(native_forced, wall_token_trace(student, prefix, forced)),
                               "free": parity(native_free, wall_token_trace(student, prefix, None))},
                     ARMS[4]: {"forced": parity(native_forced, graph_trace(graph, student, prefix, forced)),
                               "free": parity(native_free, graph_trace(graph, student, prefix, None))}}
            checks = [proof["original_ones_mask"], *(r for arm in ARMS[3:] for r in proof[arm].values())]
            qualified = all(r["same_ids"] and r["positions"] == r["bitwise_positions"]
                            and r["same_final_cache_layers"] == r["total_cache_layers"] for r in checks)
            case = {"language": lang, "context": n, "shape_capture": capture, "proof": proof, "qualified": qualified}
            result["cases"].append(case)
            save(args.report / "results.json", result)
            if not qualified:
                raise ValueError("The exact replay gate detected a measured precision difference")
            del native_forced, native_free, original_mask
            timings = []
            for i in range(WARMUPS + ROUNDS):
                direction = ARMS if (i // len(ARMS)) % 2 == 0 else ARMS[::-1]
                shift = (i + len(result["cases"])) % len(direction)
                order = direction[shift:] + direction[:shift]
                data = {"order": order}
                for arm in order:
                    model = teacher if arm == ARMS[0] else exact if arm == ARMS[1] else student
                    if arm == ARMS[2]:
                        change(input_original, output_original)
                    elif arm in ARMS[3:]:
                        change(input_fixed, output_graph)
                    data[arm] = measure(model, prefix, forced, graph if arm == ARMS[4] else None, device)
                if any(data[arm]["ids"] != data[ARMS[2]]["ids"] for arm in ARMS[3:]):
                    raise ValueError("Timed requests did not repeat the proven exact predictions")
                if i >= WARMUPS:
                    timings.append(data)
            paired = {}
            for a, b in PAIRS:
                paired[f"{a}_vs_{b}"] = {}
                for metric in STATS:
                    delta = [100 * (r[a][metric] / r[b][metric] - 1) for r in timings]
                    paired[f"{a}_vs_{b}"][metric] = {"median_percent": statistics.median(delta),
                                                   "paired_ci95": interval(delta, plan["bootstrap"])}
            case.update(samples=timings, pairs=paired, medians={arm: {
                metric: statistics.median(row[arm][metric] for row in timings) for metric in STATS} for arm in ARMS})
            save(args.report / "results.json", result)
            print("Qwen exact graphs", lang, n, {arm: round(obj["wall_ms"], 3) for arm, obj in case["medians"].items()}, flush=True)
        del graph
        gc.collect()
        torch.cuda.empty_cache()
    result["gpu_end"] = gpu_snapshot(device)
    save(args.report / "results.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "run"))
    parser.add_argument("--report", type=Path, default=REPORT)
    parser.add_argument("--device", default="cuda:7", choices=("cuda:7",))
    options = parser.parse_args()
    options.report.mkdir(parents=True, exist_ok=True)
    frozen, sequences = freeze(options)
    lock = options.report / "protocol.json"
    if lock.exists() and read(lock) != frozen:
        raise ValueError("Changed a registered device, immutable checkpoint, input or code")
    if not lock.exists():
        save(lock, frozen)
    if options.action == "run":
        if (options.report / "results.json").exists():
            raise ValueError("Original proof and measurements are immutable")
        run(options, frozen, sequences)
