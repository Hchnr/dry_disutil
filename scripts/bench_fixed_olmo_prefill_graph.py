"""Diagnose fixed-shape native prefill capture and independent KV-copy costs."""

import argparse
import gc
import json
import statistics
import time
from contextlib import ExitStack
from pathlib import Path

import torch
from tokenizers import Tokenizer

from bench_fixed_olmo_prefill import MASK, cases, cuda_event, input_tensor, time_request
from bench_olmo_bpe_native import gpu_snapshot
from compression_nll import load_checkpoint
from olmo_bpe_weight_trim import source_plan

from drydistill.bpe_visibility import VisibleBPE
from drydistill.olmo_prefill_graph import FixedOlmoPrefill
from drydistill.olmo_rope import olmo_layer_rope
from drydistill.single_export import file_hash
from drydistill.single_probe import dump


def equal_cache(left, right):
    return len(left.layers) == len(right.layers) and all(
        a.get_seq_length() == b.get_seq_length() and torch.equal(a.keys, b.keys) and torch.equal(a.values, b.values)
        for a, b in zip(left.layers, right.layers, strict=True)
    )


@torch.inference_mode()
def exact_graph(model, graph, tokens):
    original = model(tokens, use_cache=True, logits_to_keep=1)
    output, cache = graph(tokens)
    different = tokens.clone()
    different[:, -1] = (different[:, -1] + 1) % model.config.vocab_size
    alternate = model(different, use_cache=True, logits_to_keep=1)
    alternate_logits, alternate_cache = graph(different)
    # The second replay must not change the first request's cache or output logits.
    real_input_exact = torch.equal(output, original.logits)
    prefix_intact = equal_cache(cache, original.past_key_values)
    different_input_exact = torch.equal(alternate_logits, alternate.logits)
    alternate_cache_exact = equal_cache(alternate_cache, alternate.past_key_values)
    logits_diff = bool(torch.any(output != alternate_logits))
    alternate_cache.reset()
    renewed_logits, renewed_cache = graph(tokens)
    reset_isolated = torch.equal(renewed_logits, original.logits) and equal_cache(renewed_cache, original.past_key_values)
    original_cache, native_logits = original.past_key_values, original.logits
    words_match = True
    for _ in range(4):
        a, b = native_logits[:, -1].argmax(-1, keepdim=True), output[:, -1].argmax(-1, keepdim=True)
        words_match = words_match and torch.equal(a, b)
        original = model(a, past_key_values=original_cache, use_cache=True, logits_to_keep=1)
        replayed = model(b, past_key_values=cache, use_cache=True, logits_to_keep=1)
        original_cache, native_logits = original.past_key_values, original.logits
        cache, output = replayed.past_key_values, replayed.logits
    return {"real_prefill_logits_exact": real_input_exact, "whole_leased_cache_exact": prefix_intact,
            "other_prompt_logits_exact": different_input_exact, "other_prompt_cache_exact": alternate_cache_exact,
            "follows_prompt_contents": logits_diff, "request_cache_reset_isolated": reset_isolated,
            "native_cached_four_greedy_exact": words_match}


@torch.inference_mode()
def time_graph(graph, model, tokenizer, item, device):
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    allocated = torch.cuda.memory_allocated(device)
    start = time.perf_counter()
    seq = tokenizer.encode(item["text"], add_special_tokens=False).ids
    if seq != item["ids"]["student"]:
        raise ValueError("The original student input changed")
    tokens = input_tensor(model, seq, item["batch"], device)
    torch.cuda.synchronize(device)
    a, b, c, d = (cuda_event() for _ in range(4))
    a.record()
    graph._replay(tokens)
    b.record()
    logits, cache = graph._lease()
    c.record()
    top = logits[:, -1].argmax(-1)
    d.record()
    d.synchronize()
    done = time.perf_counter()
    lease_bytes = sum(t.numel() * t.element_size() for layer in cache.layers for t in (layer.keys, layer.values))
    return {"replay_with_input_copy_cuda_ms": a.elapsed_time(b), "leasing_kv_and_logits_cuda_ms": b.elapsed_time(c),
            "prefill_cuda_ms": a.elapsed_time(c), "first_token_wall_ms": (done - start) * 1000,
            "scratch_peak_bytes": torch.cuda.max_memory_allocated(device) - allocated, "cache_lease_bytes": lease_bytes,
            "greedy_first_ids": top.tolist()}


@torch.inference_mode()
def run(device_name, output):
    if output.exists():
        raise FileExistsError(output)
    device = torch.device(device_name)
    torch.cuda.set_device(device)
    start_gpu = gpu_snapshot(device)
    lock = MASK / "plan.json"
    source = MASK / "native_device_pairs.json"
    plan = source_plan(lock)
    models, tokenizers = {}, {}
    for name, key in (("teacher", "teacher"), ("student", "ascii")):
        spec = plan["models"][key]
        folder = Path(spec["path"])
        if any(file_hash(folder / k) != v for k, v in spec["files"].items()):
            raise ValueError("A frozen artifact changed")
        if key == "ascii" and not spec["files"]["model.safetensors"].startswith("c4282737f122"):
            raise ValueError("Unexpected student")
        models[name] = load_checkpoint(folder, device)
        if sum(x.numel() for x in models[name].parameters()) != spec["parameters"]:
            raise ValueError("Unexpected parameter budget")
        tokenizers[name] = (VisibleBPE.from_pretrained(folder) if name == "student"
                            else Tokenizer.from_file(str(folder / "tokenizer.json")))
    workloads = list(cases(plan, json.loads(source.read_text()), tokenizers, (1,)))
    report = {"device": device_name, "initial_gpu": start_gpu,
              "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(), "requests": [],
              "plan_sha256": file_hash(lock), "timing_sha256": file_hash(source),
              "sources": {str(p): file_hash(Path(p)) for p in (Path(__file__), "src/drydistill/olmo_prefill_graph.py",
                                                               "scripts/bench_fixed_olmo_prefill.py")}}
    output.parent.mkdir(parents=True, exist_ok=True)
    for i, item in enumerate(workloads):
        student = models["student"]
        seq = input_tensor(student, item["ids"]["student"], item["batch"], device)
        begin = torch.cuda.memory_allocated(device)
        reserved = torch.cuda.memory_reserved(device)
        t0 = time.perf_counter()
        row = {**{k: v for k, v in item.items() if k not in ("ids", "text")},
               "prompt_tokens": {k: len(v) + 1 for k, v in item["ids"].items()}}
        try:
            graph = FixedOlmoPrefill(student, seq)
            torch.cuda.synchronize(device)
        except (RuntimeError, ValueError) as error:
            row["error"] = str(error)
            report["requests"].append(row)
            dump(output, report)
            print("capture_failed", item["locale"], item["byte_limit"], error, flush=True)
            continue
        row["setup"] = {"capture_ms": 1000 * (time.perf_counter() - t0),
                        "incremental_allocated_bytes": torch.cuda.memory_allocated(device) - begin,
                        "incremental_reserved_bytes": torch.cuda.memory_reserved(device) - reserved}
        with ExitStack() as stack:
            for model in models.values():
                stack.enter_context(olmo_layer_rope(model))
            row["exact"] = exact_graph(student, graph, seq)
            measures = []
            for rep in range(5):
                names = ("teacher", "student", "graph")
                rotate = (i + rep) % len(names)
                order = names[rotate:] + names[:rotate]
                values = {"order": order}
                for arm in order:
                    kind = "student" if arm == "graph" else arm
                    if arm == "graph":
                        values[arm] = time_graph(graph, student, tokenizers[kind], item, device)
                    else:
                        values[arm] = time_request(models[kind], tokenizers[kind], item, kind, device)
                if rep:
                    measures.append(values)
        row["paired"] = measures
        row["paired_change_first_token_percent"] = statistics.median(
            100 * (p["graph"]["first_token_wall_ms"] / p["student"]["first_token_wall_ms"] - 1) for p in measures
        )
        report["requests"].append(row)
        dump(output, report)
        print(item["locale"], item["byte_limit"], row["exact"], row["paired_change_first_token_percent"], flush=True)
        del graph
        gc.collect()
        torch.cuda.empty_cache()
    report["final_gpu"] = gpu_snapshot(device)
    dump(output, report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cuda:2", "cuda:3"), default="cuda:2")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.device, args.output)
