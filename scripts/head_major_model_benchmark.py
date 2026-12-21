"""Compare the full teacher and three student cache implementations under CUDA graphs."""

import argparse
import json
from pathlib import Path
from statistics import mean, median

import torch
from compression_nll import load_checkpoint
from packed_decode_benchmark import logit_agreement
from query_compact_diagnostics import read_tokens
from tokenizers import Tokenizer

from drydistill.eval_data import sha256
from drydistill.head_major_decode import HeadMajorDecoder
from drydistill.olmo_rope import olmo_layer_rope
from drydistill.static_packed_decode import StaticDecoder


def benchmark(teacher, student, prefix, continuation, args):
    batch, context = prefix.shape
    capacity = context + continuation.shape[1]
    names = ("teacher_flash", "student_flash", "student_packed", "student_head_major")
    decoders = []
    memory = {}
    host_bytes = {}

    def record(name, call):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        before = torch.cuda.memory_allocated()
        result = call()
        torch.cuda.synchronize()
        memory[name] = {"before_bytes": before, "after_bytes": torch.cuda.memory_allocated(),
                        "peak_bytes": torch.cuda.max_memory_allocated(),
                        "peak_reserved_bytes": torch.cuda.max_memory_reserved()}
        return result

    def prefill(model):
        cache = None
        with olmo_layer_rope(model):
            for part in prefix.split(args.prefill_chunk, dim=1):
                cache = model(part, past_key_values=cache, use_cache=True, logits_to_keep=1).past_key_values
        return cache

    def seed(cache, decoder):
        if not args.host_prefill:
            decoder.seed(cache, context)
            return
        for state, (keys, values) in zip(decoder.states, cache, strict=True):
            state.seed(keys.to(prefix.device), values.to(prefix.device), context)
        decoder.position.fill_(context)
        decoder.length = context

    for label, model, factories in (
        ("teacher", teacher, (("teacher_flash", lambda: StaticDecoder(teacher, batch, capacity, packed=False)),)),
        ("student", student, (
            ("student_flash", lambda: StaticDecoder(student, batch, capacity, packed=False)),
            ("student_packed", lambda: StaticDecoder(student, batch, capacity)),
            ("student_head_major", lambda: HeadMajorDecoder(student, batch, capacity, block_t=args.block,
                                                            warps=args.warps, fuse_rotary=not args.separate_rotary)),
        )),
    ):
        cache = record(f"{label}_prefill", lambda: prefill(model))
        if args.host_prefill:
            cache = record(f"{label}_to_host", lambda: [(layer.keys.cpu(), layer.values.cpu()) for layer in cache.layers])
            host_bytes[label] = sum(t.numel() * t.element_size() for layer in cache for t in layer)
            torch.cuda.empty_cache()
        for name, factory in factories:
            decoder = record(f"{name}_graph_init", factory)
            record(f"{name}_seed", lambda: seed(cache, decoder))
            decoders.append(decoder)
        del cache
        torch.cuda.empty_cache()
    timings = {name: [] for name in names}
    distances = {name: [] for name in ("student_flash", "student_packed")}
    for step, token in enumerate(continuation.split(1, dim=1)):
        logits = [None for _ in decoders]
        for offset in range(len(decoders)):
            index = (step + offset) % len(decoders)
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            logits[index] = decoders[index].step(token)
            end.record()
            end.synchronize()
            if step >= args.warmup:
                timings[names[index]].append(start.elapsed_time(end))
        if step >= args.warmup:
            for name, output in zip(distances, logits[1:3], strict=True):
                distances[name].append(logit_agreement(output, logits[3]))
    return {
        "batch": batch, "context": context, "reserved_capacity": capacity,
        "decode_timings_ms": timings, "decode_median_ms": {name: median(t) for name, t in timings.items()},
        "cache_bytes": {name: decoder.cache_bytes() for name, decoder in zip(names, decoders, strict=True)},
        "cuda_process_memory": memory, "prefill_host_buffer_bytes": host_bytes,
        "student_head_major_agreement": {
            name: {"top1_agreement": mean(r["top1_agreement"] for r in values),
                   "mean_kl": mean(r["mean_kl"] for r in values),
                   "max_abs_logit_difference": max(r["max_abs_logit_difference"] for r in values)}
            for name, values in distances.items()
        },
    }


@torch.inference_mode()
def run(args):
    torch.cuda.set_device(args.device)
    tokenizer_path = args.teacher / "tokenizer.json"
    if sha256(tokenizer_path) != sha256(args.student / "tokenizer.json"):
        raise ValueError("Checkpoints must share the tokenizer")
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    docs, ids = read_tokens(args.data, tokenizer, max(args.lengths) + args.steps + args.warmup, args.device)
    teacher = load_checkpoint(args.teacher, args.device)
    student = load_checkpoint(args.student, args.device)
    if teacher.dtype != torch.bfloat16 or student.dtype != teacher.dtype:
        raise ValueError("Expected matching BF16 teacher and student")
    report = {
        "teacher": str(args.teacher), "student": str(args.student),
        "parameters": {"teacher": sum(x.numel() for x in teacher.parameters()),
                       "student": sum(x.numel() for x in student.parameters())},
        "student_mapping_sha256": sha256(args.student / "mapping.json"),
        "device": torch.cuda.get_device_name(), "dtype": str(teacher.dtype), "documents": docs[:max(args.batches)],
        "tile": {"tokens": args.block, "warps": args.warps}, "untimed_prefill_chunk": args.prefill_chunk,
        "host_prefill": args.host_prefill, "fused_rotary": not args.separate_rotary,
        "warmup": args.warmup, "steps": args.steps, "torch": torch.__version__,
        "measurement": "Same forced tokens, BF16, official layer-specific RoPE, rotating CUDA graph order",
        "results": [],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for batch in args.batches:
        for context in args.lengths:
            row = benchmark(teacher, student, ids[:batch, :context],
                            ids[:batch, context:context + args.steps + args.warmup], args)
            report["results"].append(row)
            args.output.write_text(json.dumps(report, indent=2) + "\n")
            print(context, batch, row["decode_median_ms"], row["student_head_major_agreement"], flush=True)
            torch.cuda.empty_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher", type=Path, default=Path("data/models/olmo-base"))
    parser.add_argument("--student", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("data/pg19_long"))
    parser.add_argument("--device", default="cuda:1")
    parser.add_argument("--lengths", type=int, nargs="+", default=[8192, 2048])
    parser.add_argument("--batches", type=int, nargs="+", default=[1])
    parser.add_argument("--warmup", type=int, default=6)
    parser.add_argument("--steps", type=int, default=48)
    parser.add_argument("--prefill-chunk", type=int, default=512)
    parser.add_argument("--block", type=int, default=64)
    parser.add_argument("--warps", type=int, default=4)
    parser.add_argument("--host-prefill", action="store_true",
                        help="Stage untimed prefill K/V in process RAM, one layer at a time back to CUDA")
    parser.add_argument("--separate-rotary", action="store_true", help="Benchmark transposed cache without fused RoPE")
    run(parser.parse_args())
