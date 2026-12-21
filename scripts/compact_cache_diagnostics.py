"""Check logits and cache allocation with packed rotary-plane storage."""

import argparse
import json
from contextlib import nullcontext
from pathlib import Path

import torch
from compression_nll import load_checkpoint
from query_compact_diagnostics import read_tokens
from tokenizers import Tokenizer
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers import DynamicCache

from drydistill.compact_cache import CompactDynamicCache, kv_bytes


@torch.inference_mode()
def measure(args):
    device = args.device
    tokenizer = Tokenizer.from_file(str(args.model / "tokenizer.json"))
    ids, inputs = read_tokens(args.data, tokenizer, args.length + args.decode_steps, device)
    prompt = inputs[:1, : args.length]
    remaining = inputs[:1, args.length :]
    model = load_checkpoint(args.model, device)
    standard = DynamicCache(config=model.config)
    compact = CompactDynamicCache(model)
    a = model(prompt, past_key_values=standard, use_cache=True).logits
    b = model(prompt, past_key_values=compact, use_cache=True).logits
    prefill = {
        "logits_max_difference": float((a.float() - b.float()).abs().max()),
        "top1_agreement": float((a.argmax(-1) == b.argmax(-1)).float().mean()),
        "standard": kv_bytes(standard),
        "compact": kv_bytes(compact),
    }
    decode_delta = []
    decode_same_top1 = []
    for tokens in remaining.split(1, dim=1):
        a = model(tokens, past_key_values=standard, use_cache=True).logits
        b = model(tokens, past_key_values=compact, use_cache=True).logits
        decode_delta.append(float((a.float() - b.float()).abs().max()))
        decode_same_top1.append(bool(torch.equal(a.argmax(-1), b.argmax(-1))))
    report = {
        "prompt_tokens": args.length,
        "id": ids[0],
        "prefill": prefill,
        "decode_max_differences": decode_delta,
        "decode_top1_agreement": decode_same_top1,
        "decode_standard": kv_bytes(standard),
        "decode_compact": kv_bytes(compact),
        "device": torch.cuda.get_device_name(device),
        "sdpa_backend": args.backend,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


def run(args):
    if args.length < 1 or args.decode_steps < 1:
        raise ValueError("Require a nonempty prompt and decode")
    context = sdpa_kernel(SDPBackend.MATH) if args.backend == "math" else nullcontext()
    with context:
        measure(args)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("data/pg19"))
    parser.add_argument("--device", default="cuda:3")
    parser.add_argument("--length", type=int, default=1024)
    parser.add_argument("--decode-steps", type=int, default=8)
    parser.add_argument("--backend", choices=("default", "math"), default="default")
    run(parser.parse_args())
