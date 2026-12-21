"""Compare the compressed checkpoint and its teacher under the same CUDA graphs."""

import argparse
import json
from pathlib import Path
from statistics import median

import torch
from compression_nll import load_checkpoint
from query_compact_diagnostics import read_tokens
from tokenizers import Tokenizer

from drydistill.eval_data import sha256
from drydistill.olmo_rope import olmo_layer_rope
from drydistill.static_packed_decode import StaticDecoder


def case(teacher, student, prefix, continuation, warmup, prefill_chunk):
    batch, context = prefix.shape
    capacity = context + continuation.shape[1]
    names = ("teacher_flash", "student_flash", "student_packed")
    decoders = [StaticDecoder(model, batch, capacity, packed=packed)
                for model, packed in ((teacher, False), (student, False), (student, True))]
    for model, selected in ((teacher, decoders[:1]), (student, decoders[1:])):
        cache = None
        with olmo_layer_rope(model):
            for part in prefix.split(prefill_chunk, dim=1):
                cache = model(part, past_key_values=cache, use_cache=True, logits_to_keep=1).past_key_values
        for decoder in selected:
            decoder.seed(cache, context)
        del cache
    timings = [[] for _ in names]
    agreement = 0
    for step, token in enumerate(continuation.split(1, dim=1)):
        logits = [None] * len(decoders)
        for offset in range(len(decoders)):
            index = (step + offset) % len(decoders)
            start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
            start.record()
            logits[index] = decoders[index].step(token)
            end.record()
            end.synchronize()
            if step >= warmup:
                timings[index].append(start.elapsed_time(end))
        if step >= warmup:
            agreement += int((logits[1].argmax(-1) == logits[2].argmax(-1)).sum())
    return {"context": context, "batch": batch,
            "decode_timings_ms": dict(zip(names, timings, strict=True)),
            "decode_median_ms": dict(zip(names, map(median, timings), strict=True)),
            "cache_bytes": dict(zip(names, (d.cache_bytes() for d in decoders), strict=True)),
            "student_top1_matches": agreement, "forced_student_tokens": batch * len(timings[0])}


@torch.inference_mode()
def run(args):
    torch.cuda.set_device(args.device)
    source = args.teacher / "tokenizer.json"
    if sha256(source) != sha256(args.student / "tokenizer.json"):
        raise ValueError("Different tokenizers")
    tokenizer = Tokenizer.from_file(str(source))
    documents, ids = read_tokens(args.data, tokenizer, max(args.lengths) + args.warmup + args.steps, args.device)
    teacher = load_checkpoint(args.teacher, args.device)
    student = load_checkpoint(args.student, args.device)
    report = {
        "checkpoints": {"teacher": str(args.teacher), "student": str(args.student)},
        "parameters": {"teacher": sum(x.numel() for x in teacher.parameters()),
                       "student": sum(x.numel() for x in student.parameters())},
        "student_mapping_sha256": sha256(args.student / "mapping.json"),
        "device": torch.cuda.get_device_name(args.device),
        "documents": documents[:max(args.batches)],
        "measurement": "Same forced tokens, BF16, layer-specific RoPE and alternating CUDA graph order",
        "untimed_prefill_chunk": args.prefill_chunk,
        "results": [],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for batch in args.batches:
        for length in args.lengths:
            tokens = ids[:batch, :length]
            continuation = ids[:batch, length:length + args.warmup + args.steps]
            row = case(teacher, student, tokens, continuation, args.warmup, args.prefill_chunk)
            report["results"].append(row)
            args.output.write_text(json.dumps(report, indent=2) + "\n")
            print(batch, length, row["decode_median_ms"], flush=True)
            torch.cuda.empty_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher", type=Path, default=Path("data/models/olmo-base"))
    parser.add_argument("--student", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("data/pg19_long"))
    parser.add_argument("--device", default="cuda:3")
    parser.add_argument("--lengths", type=int, nargs="+", default=[2048, 8192])
    parser.add_argument("--batches", type=int, nargs="+", default=[1, 2])
    parser.add_argument("--warmup", type=int, default=6)
    parser.add_argument("--steps", type=int, default=48)
    parser.add_argument("--prefill-chunk", type=int, default=2048)
    args = parser.parse_args()
    if (not 1 <= min(args.batches) <= max(args.batches) <= 4 or min(args.lengths) < 128
            or args.steps < 2 or args.warmup < 1 or args.prefill_chunk < 1):
        parser.error("Use valid batches and contexts with enough measured steps")
    run(args)
