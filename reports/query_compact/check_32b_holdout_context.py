"""Exercise the frozen sharded scorer at the 32B width and 8K holdout context."""

import argparse
import json
from pathlib import Path

import torch
from accelerate import dispatch_model
from long_book_nll import collect
from transformers import AutoConfig, AutoModelForCausalLM

from drydistill.eval_data import sha256
from drydistill.eval_score import batches, score_task, wiki_windows
from drydistill.olmo_rope import olmo_layer_rope


@torch.inference_mode()
def run(args):
    frozen = json.loads(args.freeze.read_text())
    for name in ("src/drydistill/olmo_rope.py", "src/drydistill/eval_score.py"):
        if sha256(name) != frozen["code_sha256"][name]:
            raise ValueError(f"Run from the original frozen workspace: {name}")
    if sha256(args.source / "config.json") != frozen["source_files"]["config.json"]:
        raise ValueError("Unexpected 32B model config")
    cfg = AutoConfig.from_pretrained(args.source, local_files_only=True)
    cfg.num_hidden_layers = 2
    cfg.layer_types = ["sliding_attention", "full_attention"]
    first, second = frozen["devices"]
    torch.manual_seed(20261218)
    with torch.device(first):
        model = AutoModelForCausalLM.from_config(cfg, dtype=torch.bfloat16, attn_implementation="sdpa").eval()
    if any(buf.dtype != torch.float32 for name, buf in model.model.rotary_emb.named_buffers()
           if name.endswith("inv_freq")):
        raise ValueError("RoPE frequencies must remain FP32")
    model = dispatch_model(model, {"model.embed_tokens": first, "model.layers.0": first,
                                   "model.layers.1": second, "model.rotary_emb": first,
                                   "model.norm": first, "lm_head": first}, main_device=first)
    devices = [first, second]
    outcomes = {}
    for length, documents in ((2048, 4), (8192, 1)):
        inputs = list(batches([
            window for index in range(documents)
            for window in wiki_windows(str(index), [i % 1000 + 1 for i in range(length)], length)
        ], 8192))
        for device in devices:
            torch.cuda.synchronize(device)
        torch.cuda.empty_cache()
        allocated = [torch.cuda.memory_allocated(device) for device in devices]
        reserved = [torch.cuda.memory_reserved(device) for device in devices]
        for device in devices:
            torch.cuda.reset_peak_memory_stats(device)
        with olmo_layer_rope(model):
            rows = (collect(model, inputs, 2048, first) if length == 8192
                    else score_task(model, inputs, chunk=2048, fused=True))
        if len(rows) != documents:
            raise ValueError("Fused scoring produced an incomplete control")
        outcomes[str(length)] = {
            "documents": len(rows), "scored_tokens": sum(row["tokens"] for row in rows),
            "peak_added_allocated_mib": [round((torch.cuda.max_memory_allocated(device) - baseline) / 2**20, 1)
                                         for device, baseline in zip(devices, allocated, strict=True)],
            "peak_added_reserved_mib": [round((torch.cuda.max_memory_reserved(device) - baseline) / 2**20, 1)
                                        for device, baseline in zip(devices, reserved, strict=True)],
        }
    args.output.write_text(json.dumps({
        "kind": "two synthetic BF16 layers at official 32B width, one plain sliding and one full YaRN",
        "devices": devices, "head_dim": cfg.hidden_size // cfg.num_attention_heads,
        "query_heads": cfg.num_attention_heads, "kv_heads": cfg.num_key_value_heads,
        "sliding_window": cfg.sliding_window, "vocabulary": cfg.vocab_size,
        "frozen_runtime_sha256": sha256(args.freeze), "controls": outcomes,
    }, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--freeze", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    run(parser.parse_args())
