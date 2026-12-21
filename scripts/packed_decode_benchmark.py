"""Paired end-to-end decode measurements using one OLMo checkpoint."""

import argparse
import json
from pathlib import Path
from statistics import mean, median

import torch
from compression_nll import load_checkpoint
from query_compact_diagnostics import read_tokens
from tokenizers import Tokenizer
from transformers import DynamicCache

from drydistill.compact_cache import CompactDynamicCache, kv_bytes
from drydistill.olmo_rope import olmo_layer_rope
from drydistill.packed_decode import PackedDecodeCache, packed_decoding


def predict(model, tokens, cache):
    return model(tokens, past_key_values=cache, use_cache=True, logits_to_keep=1).logits


def take_measurement(model, prompt, continuation, warmup, fuse_norm, dense_only=False, pair_only=False):
    if pair_only:
        names = ["unpacked", "direct_fused_norm"]
        caches = [CompactDynamicCache(model), PackedDecodeCache(model, fuse_norm=True)]
    else:
        names = ["dense_cache"]
        caches = [DynamicCache(config=model.config)]
    if not dense_only and not pair_only:
        names.extend(("unpacked", "direct"))
        caches.extend((CompactDynamicCache(model), PackedDecodeCache(model)))
        if fuse_norm:
            names.append("direct_fused_norm")
            caches.append(PackedDecodeCache(model, fuse_norm=True))
    timings = {name: [] for name in names}
    drifts = {name: [] for name in names[1:]}
    prefill_kl = {}
    with packed_decoding(model):
        prefill = [predict(model, prompt, cache) for cache in caches]
        for name, logits in zip(names[1:], prefill[1:], strict=True):
            prefill_kl[name] = logit_agreement(prefill[0], logits)
        for i, tokens in enumerate(continuation.split(1, dim=1)):
            current = [None] * len(caches)
            for offset in range(len(caches)):
                index = (offset + i) % len(caches)
                start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                start.record()
                current[index] = predict(model, tokens, caches[index])
                end.record()
                end.synchronize()
                if i >= warmup:
                    timings[names[index]].append(start.elapsed_time(end))
            if i >= warmup:
                for name, logits in zip(names[1:], current[1:], strict=True):
                    drifts[name].append(logit_agreement(current[0], logits))
    return {
        "context": prompt.shape[1],
        "batch": prompt.shape[0],
        "decode_timings_ms": timings,
        "decode_median_ms": {name: median(values) for name, values in timings.items()},
        "prefill_logit_distance": prefill_kl,
        "decode_logit_distance": {
            name: {
                "max_abs_logit_difference": max(r["max_abs_logit_difference"] for r in rows),
                "mean_kl": mean(r["mean_kl"] for r in rows),
                "top1_agreement": mean(r["top1_agreement"] for r in rows),
            }
            for name, rows in drifts.items()
        },
        "cache_bytes": {name: kv_bytes(cache) for name, cache in zip(names, caches, strict=True)},
        "direct_attention_calls": {
            name: cache.native_calls for name, cache in zip(names, caches, strict=True) if isinstance(cache, PackedDecodeCache)
        },
        "expanded_key_reads": {
            name: cache.dense_key_reads for name, cache in zip(names, caches, strict=True) if isinstance(cache, PackedDecodeCache)
        },
    }


def logit_agreement(ref, cmp):
    a, b = ref.float(), cmp.float()
    log_a, log_b = a.log_softmax(-1), b.log_softmax(-1)
    return {
        "max_abs_logit_difference": float((a - b).abs().max()),
        "mean_kl": float(((log_a - log_b) * log_a.exp()).sum(dim=-1).mean()),
        "top1_agreement": float((a.argmax(-1) == b.argmax(-1)).float().mean()),
    }


@torch.inference_mode()
def run(args):
    torch.cuda.set_device(args.device)
    if min(args.lengths) < 128 or not 1 <= args.batch <= 4 or args.warmup < 1 or args.steps < 2:
        raise ValueError("Use decode with a nonempty warmup, batch 1–4, and context of at least 128")
    tokenizer = Tokenizer.from_file(str(args.model / "tokenizer.json"))
    ids, tokens = read_tokens(
        args.data, tokenizer, max(args.lengths) + args.warmup + args.steps, args.device,
    )
    model = load_checkpoint(args.model, args.device)
    results = []
    with olmo_layer_rope(model, enabled=args.olmo_layer_rope):
        for length in args.lengths:
            prompt = tokens[: args.batch, :length]
            continuation = tokens[: args.batch, length : length + args.warmup + args.steps]
            row = take_measurement(
                model, prompt, continuation, args.warmup, args.fuse_norm, args.dense_only, args.pair_only,
            )
            if not all(row["direct_attention_calls"].values()):
                raise RuntimeError("The model never used direct packed attention")
            results.append(row)
            print(length, row["decode_median_ms"], row["direct_attention_calls"], flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps({
            "checkpoint": str(args.model),
            "document_ids": ids[: args.batch],
            "device": torch.cuda.get_device_name(args.device),
            "olmo_layer_rope": args.olmo_layer_rope,
            "measurement": "alternating routes with CUDA events; identical forced continuation tokens",
            "results": results,
        }, indent=2) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("data/pg19"))
    parser.add_argument("--device", default="cuda:2")
    parser.add_argument("--lengths", type=int, nargs="+", default=[1024])
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=4)
    parser.add_argument("--steps", type=int, default=24)
    parser.add_argument("--olmo-layer-rope", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--fuse-norm", action="store_true")
    mode.add_argument("--dense-only", action="store_true")
    mode.add_argument("--pair-only", action="store_true", help="Measure only reconstructed and fused compact cache paths")
    run(parser.parse_args())
