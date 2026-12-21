"""Score the frozen fused student after a separately chosen Q/K compression."""

import argparse
import csv
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from compression_nll import load_checkpoint
from tokenizers import Tokenizer

from drydistill.eval_data import sha256
from drydistill.eval_report import interval, paired_accuracy
from drydistill.generation import DIAG, FORMAL, early_stop, load_rows, prompt, score
from drydistill.olmo_decode import Decoder


def score_task(log, items, config, tokenizer, decoder, judges):
    generated = decoder.generate(items, config["stops"], tokenizer, early_stop)
    pending = []
    for i, (row, text, tokens, reason) in enumerate(generated, start=1):
        result = {"id": row["id"], "task": row["task"], "text": text, "tokens": tokens, "finish": reason}
        pending.append((result, judges.submit(score, row, text)))
        if i % 64 == 0:
            for record, job in pending:
                log.write(json.dumps(record | job.result(), ensure_ascii=False) + "\n")
            pending.clear()
            print(i, "/", len(items), flush=True)
    for record, job in pending:
        log.write(json.dumps(record | job.result(), ensure_ascii=False) + "\n")


@torch.inference_mode()
def run(args):
    tasks = FORMAL if args.mode == "formal" else DIAG
    fixed = Path("configs/generation.json")
    config = json.loads(fixed.read_text())
    torch.cuda.set_device(args.device)
    torch.manual_seed(config["seed"])
    torch.set_num_threads(6)
    if sha256(config["tokenizer"]) != sha256(args.model / "tokenizer.json"):
        raise ValueError("The compact checkpoint uses a different tokenizer")
    manifest = Path("data/diagnostics/manifest.json")
    files = json.loads(manifest.read_text())
    tokenizer = Tokenizer.from_file(config["tokenizer"])
    items = []
    for task in tasks:
        filename = f"{task}.jsonl"
        if sha256(manifest.parent / filename) != files[filename]:
            raise ValueError(f"Changed task input: {filename}")
        task_items = []
        for row in load_rows(task):
            text, new = prompt(row, config)
            task_items.append((row, tokenizer.encode(text, add_special_tokens=False).ids, new))
        items.extend(sorted(task_items, key=lambda item: len(item[1])))

    ref = args.reference
    reference = [json.loads(line) for line in ref.read_text().splitlines()]
    if {(row["task"], row["id"]) for row in reference} != {(item["task"], item["id"]) for item, _, _ in items}:
        raise ValueError("Reference responses do not cover exactly the fixed task inputs")
    settings = json.loads(ref.with_suffix(".config.json").read_text())
    if settings["config"] != config or settings["input_hash"] != sha256(manifest) or settings["batch"] != config["batch_size"]:
        raise ValueError("Reference used a different generation protocol")

    args.output.mkdir(parents=True, exist_ok=True)
    model = load_checkpoint(args.model, args.device)
    decoder = Decoder(model, batch=config["batch_size"], context=config["cache_length"])
    preflight = decoder.verify(items[0][1][:40])
    print("decoder", preflight, flush=True)
    stage = args.output / "rows.partial.jsonl"
    with stage.open("w", buffering=1) as stream, ThreadPoolExecutor(4) as judges:
        score_task(stream, items, config, tokenizer, decoder, judges)
    rows_file = args.output / "rows.jsonl"
    stage.replace(rows_file)
    rows = [json.loads(line) for line in rows_file.read_text().splitlines()]
    if len({(row["task"], row["id"]) for row in rows}) != len(items):
        raise ValueError("Incomplete scoring")
    fitted = {(row["task"], row["id"]): row for row in rows}
    stats = []
    for task in tasks:
        a = [row for row in reference if row["task"] == task]
        b = [fitted[task, row["id"]] for row in a]
        ach = [r["correct"] for r in a]
        bch = [r["correct"] for r in b]
        lo, hi = interval(paired_accuracy(bch, ach, 10_000, np.random.default_rng(config["seed"])))
        stats.append({
            "task": task, "items": len(a), "source_correct": sum(ach), "compressed_correct": sum(bch),
            "diff_pp": 100 * (np.mean(bch) - np.mean(ach)), "lo_pp": lo, "hi_pp": hi,
            "same_response": sum(x["text"] == y["text"] for x, y in zip(a, b, strict=True)),
            "source_truncated": sum(r["finish"] == "length" for r in a),
            "compressed_truncated": sum(r["finish"] == "length" for r in b),
        })
    with (args.output / "summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(stats[0]))
        writer.writeheader()
        writer.writerows(stats)
    done = {
        "checkpoint": str(args.model), "parameters": sum(p.numel() for p in model.parameters()),
        "mapping_sha256": sha256(args.model / "mapping.json"), "reference_sha256": sha256(ref),
        "config_sha256": sha256(fixed), "data_manifest_sha256": sha256(manifest),
        "decoder_sha256": sha256("src/drydistill/olmo_decode.py"), "rows_sha256": sha256(rows_file), "decoder": preflight,
    }
    (args.output / "done.json").write_text(json.dumps(done, indent=2) + "\n")
    print(stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--mode", choices=("diag", "formal"), default="formal")
    parser.add_argument("--device", default="cuda:2")
    run(parser.parse_args())
