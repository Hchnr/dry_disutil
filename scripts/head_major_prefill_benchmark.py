"""Compare native dense-cache seeding with direct prefill into the same head-major ring."""

import argparse
import hashlib
import json
import time
from pathlib import Path
from statistics import median

import torch
from compression_nll import load_checkpoint
from packed_decode_benchmark import logit_agreement
from query_compact_diagnostics import read_tokens
from tokenizers import Tokenizer

from drydistill.eval_data import sha256
from drydistill.head_major_decode import HeadMajorDecoder
from drydistill.olmo_rope import olmo_layer_rope


def ordinary_prefill(decoder, prefix, chunk_size):
    cache = None
    with olmo_layer_rope(decoder.model):
        for part in prefix.split(chunk_size, dim=1):
            result = decoder.model(part, past_key_values=cache, use_cache=True, logits_to_keep=1)
            cache = result.past_key_values
    decoder.seed(cache, prefix.shape[1])
    return result.logits


def timed(call, warm_allocator):
    torch.cuda.synchronize()
    if not warm_allocator:
        torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    resident = torch.cuda.memory_allocated()
    begin = torch.cuda.Event(enable_timing=True)
    finish = torch.cuda.Event(enable_timing=True)
    start = time.perf_counter()
    begin.record()
    logits = call()
    finish.record()
    finish.synchronize()
    row = {"cuda_ms": begin.elapsed_time(finish), "wall_ms": 1000 * (time.perf_counter()-start),
           "resident_before_bytes": resident, "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
           "scratch_peak_bytes": torch.cuda.max_memory_allocated()-resident,
           "resident_after_bytes": torch.cuda.memory_allocated(), "peak_reserved_bytes": torch.cuda.max_memory_reserved()}
    return row, logits


def measure(model, prefix, next_ids, args):
    batch, length = prefix.shape
    decoder = HeadMajorDecoder(model, batch, capacity=length+next_ids.shape[1]+1)
    methods = {"dense_then_seed": lambda: ordinary_prefill(decoder, prefix, args.chunk),
               "direct_to_ring": lambda: decoder.prefill(prefix, chunk_size=args.chunk)}
    checks = {}
    timings = {name: [] for name in methods}
    for name, prefill in methods.items():
        first = prefill()
        probes = [decoder.step(part).clone() for part in next_ids.split(1, dim=1)]
        checks[name] = first.cpu(), torch.cat(probes, dim=1).cpu()
    for repeat in range(args.repeats):
        order = tuple(methods) if repeat % 2 == 0 else tuple(reversed(methods))
        for name in order:
            row, logits = timed(methods[name], args.warm_allocator)
            timings[name].append(row)
            del logits
    agreement = {label: logit_agreement(old, new) for label, old, new in
                 zip(("prefill_logits", "decode_logits"), *checks.values(), strict=True)}
    return {"batch": batch, "prompt_tokens": length, "prefix_sha256": hashlib.sha256(prefix.cpu().numpy().tobytes()).hexdigest(),
            "decode_probe_tokens": next_ids.shape[1], "bytes_in_decode_ring": decoder.cache_bytes(),
            "comparison": agreement, "samples": timings,
            "medians": {name: {key: median(row[key] for row in series) for key in series[0]}
                        for name, series in timings.items()}}


def measure_cap(model, prefix, next_ids, args):
    batch, length = prefix.shape
    outcome = {"batch": batch, "prompt_tokens": length, "method": args.only_method, "cap_gib": args.allocator_cap}
    stage = "cache_allocation"
    try:
        decoder = HeadMajorDecoder(model, batch, capacity=length+next_ids.shape[1]+1)
        stage = "prefill"
        if args.only_method == "dense_then_seed":
            stats, logits = timed(lambda: ordinary_prefill(decoder, prefix, args.chunk), False)
        else:
            stats, logits = timed(lambda: decoder.prefill(prefix, chunk_size=args.chunk), False)
        del logits
        stage = "decode"
        for part in next_ids.split(1, dim=1):
            decoder.step(part)
        torch.cuda.synchronize()
        outcome.update(status="completed", timings=stats, decode_probe_steps=next_ids.shape[1])
    except torch.OutOfMemoryError:
        outcome.update(status="cuda_oom", stage=stage, peak_allocated_bytes=torch.cuda.max_memory_allocated())
    return outcome


@torch.inference_mode()
def run(args):
    torch.cuda.set_device(args.device)
    if args.allocator_cap is not None:
        cap = args.allocator_cap * (1 << 30)
        total = torch.cuda.get_device_properties(args.device).total_memory
        if not 0 < cap <= total:
            raise ValueError("The benchmark allocator cap must be within the device capacity")
        torch.cuda.set_per_process_memory_fraction(cap / total, device=args.device)
    tokenizer = Tokenizer.from_file(str(args.student / "tokenizer.json"))
    docs, ids = read_tokens(args.data, tokenizer, max(args.lengths) + args.probe, args.device)
    if len(docs) < max(args.batches):
        raise ValueError("Too few fixed test prompts with the requested length")
    net = load_checkpoint(args.student, args.device)
    if net.dtype != torch.bfloat16:
        raise ValueError("Use the vetted BF16 student for both prefill paths")
    report = {"model": str(args.student), "model_mapping_sha256": sha256(args.student / "mapping.json"),
              "parameters": sum(p.numel() for p in net.parameters()), "device": torch.cuda.get_device_name(),
              "conditioning_tokens": docs[:max(args.batches)], "chunk_size": args.chunk, "dtype": str(net.dtype),
              "method": ("Alternating passes, identical SDPA prefill chunks, same weights and preallocated ring"
                         if args.allocator_cap is None else "One prefill path and decode probe under an allocator cap"),
              "warm_allocator": args.warm_allocator,
              "results": []}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    benchmark = measure if args.allocator_cap is None else measure_cap
    for length in args.lengths:
        for batch in args.batches:
            result = benchmark(net, ids[:batch, :length], ids[:batch, length:length+args.probe], args)
            report["results"].append(result)
            args.output.write_text(json.dumps(report, indent=2)+"\n")
            if args.allocator_cap is None:
                print(batch, length, result["medians"], result["comparison"], flush=True)
            else:
                print(result, flush=True)
            torch.cuda.empty_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--student", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("data/pg19_long"))
    parser.add_argument("--device", default="cuda:3")
    parser.add_argument("--lengths", type=int, nargs="+", default=[2048, 8192])
    parser.add_argument("--batches", type=int, nargs="+", default=[1, 2])
    parser.add_argument("--chunk", type=int, default=512)
    parser.add_argument("--probe", type=int, default=8)
    parser.add_argument("--repeats", type=int, default=4)
    parser.add_argument("--warm-allocator", action="store_true", help="Keep cached CUDA allocations between timed calls")
    parser.add_argument("--allocator-cap", type=float, help="Per-process CUDA allocator cap in GiB")
    parser.add_argument("--only-method", choices=("dense_then_seed", "direct_to_ring"))
    args = parser.parse_args()
    if min(min(args.lengths), min(args.batches), args.chunk, args.probe, args.repeats) < 1:
        parser.error("Lengths, batches, probes, and repetitions must be positive")
    if (args.allocator_cap is None) != (args.only_method is None):
        parser.error("A capacity test needs one explicit allocator cap and one method")
    if args.allocator_cap is not None and (len(args.lengths) != 1 or len(args.batches) != 1):
        parser.error("Use a fresh process for each capped context and batch")
    run(args)
