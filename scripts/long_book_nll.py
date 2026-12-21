"""Score regular book sequences across the model's native sliding-window boundary."""

import argparse
import gc
import hashlib
import json
from pathlib import Path

import torch
from compression_nll import fingerprint, load_checkpoint, summarize
from flash_attn.ops.triton.cross_entropy import cross_entropy_loss
from tokenizers import Tokenizer

from drydistill.eval_data import read_jsonl, sha256
from drydistill.eval_run import save
from drydistill.eval_score import batches, decode_batch, wiki_windows
from drydistill.olmo_rope import olmo_layer_rope


@torch.inference_mode()
def collect(model, prepared, chunk, device):
    totals = {}
    for batch in prepared:
        states = model.model(input_ids=batch.ids.to(device), use_cache=False).last_hidden_state
        hidden = states.flatten(0, 1).index_select(0, batch.select.to(device))
        labels = batch.labels.to(device)
        losses = []
        for src, tgt in zip(hidden.split(chunk), labels.split(chunk), strict=True):
            losses.append(cross_entropy_loss(model.lm_head(src), tgt)[0])
        for row in decode_batch(batch, torch.cat(losses).cpu().numpy()):
            total = totals.setdefault(row["id"], {"id": row["id"], "nll": 0.0, "tokens": 0})
            total["nll"] += row["nll"]
            total["tokens"] += row["tokens"]
    return [totals[k] for k in sorted(totals)]


def run(args):
    task = "wiki_pg19_test"
    args.task = task
    path = args.data / f"{task}.jsonl"
    source = json.loads((args.data / "manifest.json").read_text())[task]
    if sha256(path) != source["sha256"] or not 2 <= args.context or not 1 <= args.books <= source["items"]:
        raise ValueError("Expected fixed PG-19 books and a valid context")
    models = [(alias, Path(p)) for alias, p in (spec.split("=", 1) for spec in args.models)]
    if len({name for name, _ in models}) != len(models):
        raise ValueError("Repeated aliases")
    vocab = models[0][1] / "tokenizer.json"
    tokenizer = Tokenizer.from_file(str(vocab))
    vocab_sha = sha256(vocab)
    rows = sorted(
        read_jsonl(path), key=lambda r: hashlib.sha256(("drydistill-long-ppl-v1/" + r["id"]).encode()).digest(),
    )[:args.books]
    selected = {**source, "source_items": source["items"], "items": len(rows)}
    sequences = (
        window for row in rows for window in wiki_windows(
            row["id"], tokenizer.encode(row["text"], add_special_tokens=False).ids, args.context,
        )
    )
    prepared = list(batches(sequences, args.context))
    protocol = {
        "task": task, "context_length": args.context, "tokens_per_batch": args.context,
        "logits_chunk": args.chunk, "precision": "bfloat16",
        "scorer": sha256(__file__), "native_sliding_window": True,
        "sources": [row["id"] for row in rows],
    }
    if args.olmo_layer_rope:
        protocol["olmo_layer_rope"] = sha256("src/drydistill/olmo_rope.py")
    for alias, checkpoint in models:
        if sha256(checkpoint / "tokenizer.json") != vocab_sha:
            raise ValueError("Different tokenizers")
        output = args.output / alias
        output.mkdir(parents=True, exist_ok=True)
        model = load_checkpoint(checkpoint, args.device)
        with olmo_layer_rope(model, enabled=args.olmo_layer_rope):
            records = collect(model, prepared, args.chunk, args.device)
        if len(records) != args.books:
            raise ValueError("Incomplete book scores")
        raw = output / f"{task}.jsonl"
        save(raw, records, lines=True)
        save(output / "collected.json", {
            "protocol": protocol, "data": {task: selected}, "tokenizer_sha256": vocab_sha, "limit": None,
            "alias": alias, "checkpoint": str(checkpoint), "source_hashes": fingerprint(checkpoint),
            "parameters": sum(p.numel() for p in model.parameters()),
            "tasks": {task: {"items": len(records), "sha256": sha256(raw)}},
        })
        print(alias, len(records), "books", flush=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()
    summarize(args, task, models)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/pg19_long"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--models", nargs="+", required=True)
    parser.add_argument("--context", type=int, default=8192)
    parser.add_argument("--books", type=int, default=48)
    parser.add_argument("--chunk", type=int, default=2048)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--olmo-layer-rope", action="store_true")
    run(parser.parse_args())
