"""Measure packed and FlashAttention decoding on the same fixed-address cache."""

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
from drydistill.olmo_rope import olmo_layer_rope
from drydistill.static_packed_decode import StaticDecoder


def compare(model, prefix, continuation, warmup):
    batch, length = prefix.shape
    capacity = length + continuation.shape[1]
    flash = StaticDecoder(model, batch, capacity, packed=False)
    packed = StaticDecoder(model, batch, capacity)
    with olmo_layer_rope(model):
        cache = model(prefix, use_cache=True, logits_to_keep=1).past_key_values
        for decoder in (flash, packed):
            decoder.seed(cache, length)
        first = model(continuation[:, :1], past_key_values=cache, use_cache=True, logits_to_keep=1).logits
    del cache
    decoders = (flash, packed)
    timings = ([], [])
    distances = []
    first_step = None
    for i, token in enumerate(continuation.split(1, dim=1)):
        outputs = [None, None]
        for index in (i % 2, (i + 1) % 2):
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            outputs[index] = decoders[index].step(token)
            end.record()
            end.synchronize()
            if i >= warmup:
                timings[index].append(start.elapsed_time(end))
        if i == 0:
            first_step = [logit_agreement(first, output) for output in outputs]
        if i >= warmup:
            distances.append(logit_agreement(*outputs))
    names = ("flash_full_width", "packed_triton")
    return {
        "context": length,
        "batch": batch,
        "decode_timings_ms": dict(zip(names, timings, strict=True)),
        "decode_median_ms": dict(zip(names, map(median, timings), strict=True)),
        "cache_bytes": dict(zip(names, (d.cache_bytes() for d in decoders), strict=True)),
        "first_step_vs_dynamic": dict(zip(names, first_step, strict=True)),
        "flash_to_packed": {
            "top1_agreement": mean(row["top1_agreement"] for row in distances),
            "mean_kl": mean(row["mean_kl"] for row in distances),
            "max_abs_logit_difference": max(row["max_abs_logit_difference"] for row in distances),
        },
    }


@torch.inference_mode()
def run(args):
    if min(args.lengths) < 128 or not 1 <= max(args.batches) <= 4 or min(args.batches) < 1:
        raise ValueError("Use prefix lengths of at least 128 and batches between 1 and 4")
    if args.warmup < 1 or args.steps < 2:
        raise ValueError("Use a nonempty warmup and at least two timing repetitions")
    torch.cuda.set_device(args.device)
    tokenizer = Tokenizer.from_file(str(args.model / "tokenizer.json"))
    ids, tokens = read_tokens(args.data, tokenizer, max(args.lengths) + args.warmup + args.steps, args.device)
    model = load_checkpoint(args.model, args.device)
    report = {
        "checkpoint": str(args.model),
        "checkpoint_config_sha256": sha256(args.model / "config.json"),
        "parameters": sum(p.numel() for p in model.parameters()),
        "documents": ids[:max(args.batches)],
        "device": torch.cuda.get_device_name(args.device),
        "olmo_layer_rope": True,
        "measurement": "alternating CUDA-graph replay order; one dense prefill; identical forced continuation tokens",
        "results": [],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for batch in args.batches:
        for length in args.lengths:
            row = compare(model, tokens[:batch, :length], tokens[:batch, length:length+args.warmup+args.steps], args.warmup)
            report["results"].append(row)
            args.output.write_text(json.dumps(report, indent=2) + "\n")
            print(batch, length, row["decode_median_ms"], row["flash_to_packed"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("data/pg19_long"))
    parser.add_argument("--device", default="cuda:2")
    parser.add_argument("--lengths", type=int, nargs="+", default=[2048, 8192])
    parser.add_argument("--batches", type=int, nargs="+", default=[1, 2])
    parser.add_argument("--warmup", type=int, default=4)
    parser.add_argument("--steps", type=int, default=24)
    run(parser.parse_args())
