"""Measure opt-in compact row restoration against native prefill and first token."""

import argparse
import hashlib
import json
import os
import statistics
import time
from contextlib import ExitStack, contextmanager, nullcontext
from pathlib import Path

import torch
from tokenizers import Tokenizer
from torch.nn import functional as F

from bench_fixed_olmo_mask_graph import MASK, original_inputs
from bench_olmo_bpe_native import gpu_snapshot
from compression_nll import load_checkpoint
from olmo_bpe_weight_trim import source_plan

from drydistill.bpe_visibility import VisibleBPE
from drydistill.compact_projection_prefill import CompactPrefillRows
from drydistill.olmo_rope import olmo_layer_rope
from drydistill.single_export import file_hash
from drydistill.single_probe import dump


ARMS = ("teacher_native", "student_native", "student_restore")
LOCALES = ("en", "ja")
BYTE_LIMITS = (512, 2048)
REPEATS = 5


def cuda_event():
    return torch.cuda.Event(enable_timing=True)


def cases(plan, previous, tokenizers, batches):
    for item in original_inputs(plan, previous, tokenizers):
        if item["locale"] not in LOCALES:
            continue
        for size in BYTE_LIMITS:
            text = item["text"].encode()[:size].decode(errors="ignore")
            all_ids = {role: tok.encode(text, add_special_tokens=False).ids for role, tok in tokenizers.items()}
            if any(tok.decode(all_ids[role], skip_special_tokens=False) != text for role, tok in tokenizers.items()):
                raise ValueError("Comparable original text must roundtrip")
            for batch in batches:
                yield {"locale": item["locale"], "document": item["document"], "text": text,
                       "byte_limit": size, "utf8_bytes": len(text.encode()), "batch": batch,
                       "sha256": hashlib.sha256(text.encode()).hexdigest(), "ids": all_ids}


def input_tensor(model, ids, batch, device):
    return torch.tensor([[model.config.eos_token_id, *ids]], dtype=torch.long, device=device).repeat(batch, 1)


@torch.inference_mode()
def time_request(model, tokenizer, item, family, device):
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    resident = torch.cuda.memory_allocated(device)
    start = time.perf_counter()
    ids = tokenizer.encode(item["text"], add_special_tokens=False).ids
    encoded = time.perf_counter()
    if ids != item["ids"][family]:
        raise ValueError("Unexpected native sequence")
    tokens = input_tensor(model, ids, item["batch"], device)
    torch.cuda.synchronize(device)
    in_cuda = time.perf_counter()
    a, b, c = (cuda_event() for _ in range(3))
    a.record()
    result = model(tokens, use_cache=True, logits_to_keep=1)
    b.record()
    next_tokens = result.logits[:, -1].argmax(-1)
    c.record()
    c.synchronize()
    done = time.perf_counter()
    return {"tokenize_ms": 1000 * (encoded - start), "prepare_ms": 1000 * (in_cuda - encoded),
            "prefill_cuda_ms": a.elapsed_time(b), "prefill_and_argmax_cuda_ms": a.elapsed_time(c),
            "first_token_wall_ms": 1000 * (done - start), "scratch_peak_bytes": torch.cuda.max_memory_allocated(device) - resident,
            "greedy_first_ids": next_tokens.tolist()}


@torch.inference_mode()
def exact_outputs(model, optimized, item, device):
    ids = input_tensor(model, item["ids"]["student"], item["batch"], device)
    comparisons, handles = [], []

    def witness(reference):
        def check(_module, args, actual):
            rebuilt = reference.forward(args[0])
            comparisons.append(torch.equal(actual, rebuilt))
        return check

    for pair in optimized.pairs:
        for candidate in (pair.query, pair.key):
            handles.append(candidate.module.register_forward_hook(witness(candidate)))
    try:
        initial = model.model(ids, use_cache=False).last_hidden_state
    finally:
        for handle in handles:
            handle.remove()
    with optimized.active():
        after = model.model(ids, use_cache=False).last_hidden_state
    original = model(ids, use_cache=True, logits_to_keep=1)
    with optimized.active():
        changed = model(ids, use_cache=True, logits_to_keep=1)
    prefix_match = torch.equal(initial, after)
    logits_match = torch.equal(original.logits, changed.logits)
    original_ids, changed_ids = [], []
    for _ in range(4):
        a = original.logits[:, -1].argmax(-1, keepdim=True)
        b = changed.logits[:, -1].argmax(-1, keepdim=True)
        original_ids.append(a.tolist())
        changed_ids.append(b.tolist())
        original = model(a, past_key_values=original.past_key_values, use_cache=True, logits_to_keep=1)
        with optimized.active():
            changed = model(b, past_key_values=changed.past_key_values, use_cache=True, logits_to_keep=1)
    return {"qk_exact": sum(comparisons), "qk_total": len(comparisons), "full_hidden_bitwise": prefix_match,
            "native_prefill_logits_bitwise": logits_match, "next_four_greedy_exact": original_ids == changed_ids,
            "original_four_ids": original_ids, "restored_four_ids": changed_ids,
            "hidden_max_abs": float((initial.float() - after.float()).abs().max())}


@contextmanager
def profile_ranges(model):
    allocated = {key: [] for key in ("attention", "qk", "qk_gemm", "sdpa", "ffn", "lm_head")}
    hooks = []
    qk_depth = 0
    ops = {"linear": F.linear, "scaled_dot_product_attention": F.scaled_dot_product_attention}

    def wrapped_linear(*args, **kwargs):
        if not qk_depth:
            return ops["linear"](*args, **kwargs)
        return watch("qk_gemm", ops["linear"], *args, **kwargs)

    def wrapped_sdpa(*args, **kwargs):
        return watch("sdpa", ops["scaled_dot_product_attention"], *args, **kwargs)

    def watch(label, function, *args, **kwargs):
        a, b = cuda_event(), cuda_event()
        a.record()
        result = function(*args, **kwargs)
        b.record()
        allocated[label].append((a, b))
        return result

    groups = {
        "attention": [layer.self_attn for layer in model.model.layers],
        "qk": [proj for layer in model.model.layers for proj in (layer.self_attn.q_proj, layer.self_attn.k_proj)],
        "ffn": [layer.mlp for layer in model.model.layers], "lm_head": [model.lm_head],
    }
    for label, modules in groups.items():
        for module in modules:
            starts = []

            def before(_module, _inputs, name=label, stack=starts):
                nonlocal qk_depth
                qk_depth += int(name == "qk")
                event = cuda_event()
                event.record()
                stack.append(event)

            def after(_module, _inputs, _result, name=label, stack=starts):
                nonlocal qk_depth
                end = cuda_event()
                end.record()
                allocated[name].append((stack.pop(), end))
                qk_depth -= int(name == "qk")

            hooks += [module.register_forward_pre_hook(before), module.register_forward_hook(after)]
    try:
        F.linear, F.scaled_dot_product_attention = wrapped_linear, wrapped_sdpa
        yield allocated
    finally:
        F.linear, F.scaled_dot_product_attention = ops["linear"], ops["scaled_dot_product_attention"]
        for handle in hooks:
            handle.remove()


@torch.inference_mode()
def profile(model, item, device, role):
    ids = input_tensor(model, item["ids"][role], item["batch"], device)
    rows = []
    for _ in range(2):
        with profile_ranges(model) as ranges:
            a, b = cuda_event(), cuda_event()
            a.record()
            result = model(ids, use_cache=True, logits_to_keep=1)
            b.record()
            b.synchronize()
            del result
            total = a.elapsed_time(b)
            split = {name: sum(x.elapsed_time(y) for x, y in spans) for name, spans in ranges.items()}
            if len(ranges["sdpa"]) != len(model.model.layers) or len(ranges["qk_gemm"]) != 2 * len(model.model.layers):
                raise ValueError("The probes did not observe the published complete (dense) SDPA and native Q/K GEMMs")
            rows.append({**split, "qk_restore_and_energy": split["qk"] - split["qk_gemm"],
                         "remaining": total - split["attention"] - split["ffn"] - split["lm_head"], "total": total})
    return rows


def summary(arms, records, key):
    measures = [k for k in records[0][arms[0]] if k != "greedy_first_ids"]
    medians = {arm: {m: statistics.median(r[arm][m] for r in records) for m in measures} for arm in arms}
    changes = {ref: {m: statistics.median(100 * (p["student_restore"][m] / p[ref][m] - 1) for p in records)
                     for m in measures if all(p[ref][m] for p in records)} for ref in ("teacher_native", "student_native")}
    return {key: medians, "paired_by_reference_percent": changes}


@torch.inference_mode()
def run(args):
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8" or args.output.exists():
        raise ValueError("Use a new result path and set deterministic cuBLAS before loading CUDA")
    torch.use_deterministic_algorithms(True)
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    path = MASK / "plan.json"
    prior = MASK / "native_device_pairs.json"
    plan = source_plan(path)
    timing = json.loads(prior.read_text())
    if (not plan["models"]["ascii"]["files"]["model.safetensors"].startswith("c4282737f122")
            or timing["plan_sha256"] != file_hash(path)):
        raise ValueError("Invalid frozen model or original timing provenance")
    initial = gpu_snapshot(device)
    models, tokenizers, resident = {}, {}, {}
    for name, key in (("teacher", "teacher"), ("student", "ascii")):
        case = plan["models"][key]
        folder = Path(case["path"])
        if any(file_hash(folder / k) != v for k, v in case["files"].items()):
            raise ValueError("A fixed model or tokenizer was changed")
        before = torch.cuda.memory_allocated(device)
        models[name] = load_checkpoint(folder, device)
        resident[name] = torch.cuda.memory_allocated(device) - before
        if sum(t.numel() for t in models[name].parameters()) != case["parameters"]:
            raise ValueError("Incorrect physical parameter budget")
        tokenizers[name] = (VisibleBPE.from_pretrained(folder) if name == "student"
                            else Tokenizer.from_file(str(folder / "tokenizer.json")))
    fixed = list(cases(plan, timing, tokenizers, args.batches))
    before = torch.cuda.memory_allocated(device)
    setup_start = time.perf_counter()
    optimized = CompactPrefillRows(models["student"])
    torch.cuda.synchronize(device)
    setup_end = time.perf_counter()
    overhead = torch.cuda.memory_allocated(device) - before
    evidence = {
        "plan_sha256": file_hash(path), "original_pairs_sha256": file_hash(prior), "device": args.device,
        "initial_gpu": initial, "weights_allocated_bytes": resident, "prefill_runtime_overhead_bytes": overhead,
        "prefill_runtime_setup_wall_ms": (setup_end - setup_start) * 1000,
        "deterministic_algorithms": True, "workspace": ":4096:8",
        "batches": args.batches, "byte_limits": BYTE_LIMITS, "requests": [],
        "sources": {str(name): file_hash(name) for name in (Path(__file__), Path("src/drydistill/compact_projection_prefill.py"),
                    Path("src/drydistill/query_compact.py"), Path("src/drydistill/olmo_rope.py"), Path("scripts/compression_nll.py"))},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with ExitStack() as contexts:
        for model in models.values():
            contexts.enter_context(olmo_layer_rope(model, enabled=True))
        for i, case in enumerate(fixed):
            exact = exact_outputs(models["student"], optimized, case, device)
            correct = (exact["qk_exact"] == exact["qk_total"] == 64 and exact["full_hidden_bitwise"]
                       and exact["native_prefill_logits_bitwise"] and exact["next_four_greedy_exact"])
            records = []
            if not correct:
                evidence["requests"].append({**{k: v for k, v in case.items() if k not in ("ids", "text")}, "exact": exact})
                dump(args.output, evidence)
                raise ValueError("The opt-in runtime changed native math")
            for j in range(REPEATS):
                rotate = (i + j) % len(ARMS)
                order = ARMS[rotate:] + ARMS[:rotate]
                if i % 2:
                    order = order[::-1]
                record = {"order": order}
                for label in order:
                    family = label.split("_")[0]
                    with optimized.active() if label == "student_restore" else nullcontext():
                        record[label] = time_request(models[family], tokenizers[family], case, family, device)
                if j:
                    records.append(record)
            measured = {}
            for label in ARMS:
                family = label.split("_")[0]
                with optimized.active() if label == "student_restore" else nullcontext():
                    measured[label] = profile(models[family], case, device, family)
            row = {**{k: v for k, v in case.items() if k not in ("ids", "text")}, "exact": exact,
                   "prompt_tokens": {k: len(v) + 1 for k, v in case["ids"].items()}, "paired": records,
                   "profiles": measured, **summary(ARMS, records, "medians")}
            evidence["requests"].append(row)
            dump(args.output, evidence)
            print(case["locale"], case["byte_limit"], case["batch"], row["prompt_tokens"],
                  {a: round(row["medians"][a]["first_token_wall_ms"], 3) for a in ARMS},
                  round(row["paired_by_reference_percent"]["student_native"]["first_token_wall_ms"], 3), flush=True)
    evidence["final_gpu"] = gpu_snapshot(device)
    evidence["all_native_math_exact"] = all(p["exact"]["native_prefill_logits_bitwise"] for p in evidence["requests"])
    dump(args.output, evidence)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cuda:2", "cuda:3"), default="cuda:2")
    parser.add_argument("--batches", type=int, choices=(1, 2), nargs="+", default=(1, 2))
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args())
