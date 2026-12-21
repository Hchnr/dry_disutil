"""Score teacher and dense students on identical held-out inputs within a tokenizer."""

import argparse
import csv
import gc
import json
import math
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM

from drydistill.eval_data import sha256
from drydistill.eval_report import interval, paired_accuracy, paired_ppl, read_run
from drydistill.eval_run import save, task_inputs
from drydistill.eval_score import score_task
from drydistill.olmo_rope import olmo_layer_rope

COMPACT_PROJECTIONS = {"compact_query", "compact_key"}
STRUCTURED_CONFIGS = {"intermediate_sizes", "compact_value"} | COMPACT_PROJECTIONS


def fingerprint(path):
    return {
        name: sha256(path / name)
        for name in ("config.json", "source.json", "mapping.json")
        if (path / name).exists()
    }


def load_checkpoint(checkpoint, device):
    config = json.loads((checkpoint / "config.json").read_text())
    if config.keys() & STRUCTURED_CONFIGS:
        from drydistill.width_search import load_variable

        return load_variable(checkpoint, device)
    model, loading = AutoModelForCausalLM.from_pretrained(
        checkpoint,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        local_files_only=True,
        device_map={"": device},
        output_loading_info=True,
    )
    if any(loading.get(k) for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
        raise ValueError(f"non-strict load: {checkpoint} {loading}")
    return model.eval()


def collect(args, task, corpus, tokenizer_sha256, prepared, alias, checkpoint):
    folder = args.output / alias
    metadata = {
        "protocol": {
            "task": task,
            "context_length": args.context,
            "tokens_per_batch": args.tokens_per_batch,
            "logits_chunk": args.logits_chunk,
            "fused_cross_entropy": args.fused,
            "precision": "bfloat16",
            "scorer": sha256("src/drydistill/eval_score.py"),
        },
        "tokenizer_sha256": tokenizer_sha256,
        "alias": alias,
        "checkpoint": str(checkpoint),
        "source_hashes": fingerprint(checkpoint),
        "data": {task: corpus},
        "limit": None,
    }
    if sha256(checkpoint / "tokenizer.json") != tokenizer_sha256:
        raise ValueError(f"tokenizer differs for {alias}")
    config = json.loads((checkpoint / "config.json").read_text())
    if config.keys() & STRUCTURED_CONFIGS:
        metadata["structure_loader"] = {"width_search": sha256("src/drydistill/width_search.py")}
        if config.keys() & COMPACT_PROJECTIONS:
            metadata["structure_loader"]["query_compact"] = sha256("src/drydistill/query_compact.py")
        if "compact_value" in config:
            metadata["structure_loader"]["value_compact"] = sha256("src/drydistill/value_compact.py")
    if args.olmo_layer_rope:
        metadata["protocol"]["olmo_layer_rope"] = sha256("src/drydistill/olmo_rope.py")
    marker = folder / "collected.json"
    if marker.exists():
        previous, _ = read_run(folder)
        if any(previous.get(k) != v for k, v in metadata.items()):
            raise ValueError(f"evaluation input changed: use a new output directory for {alias}")
        print(f"Already evaluated {alias}", flush=True)
        return
    folder.mkdir(parents=True, exist_ok=True)
    model = load_checkpoint(checkpoint, args.device)
    metadata["parameters"] = sum(p.numel() for p in model.parameters())
    with olmo_layer_rope(model, enabled=args.olmo_layer_rope):
        rows = score_task(model, prepared, args.logits_chunk, args.fused)
    if len(rows) != corpus["items"]:
        raise ValueError(f"incomplete analysis for {alias}")
    raw = folder / f"{task}.jsonl"
    save(raw, rows, lines=True)
    save(marker, {**metadata, "tasks": {task: {"items": len(rows), "sha256": sha256(raw)}}})
    print(f"{alias}: evaluated {len(rows)} inputs", flush=True)
    del model
    gc.collect()
    torch.cuda.empty_cache()


def summarize(args, task, models):
    ref, records = read_run(args.output / models[0][0])
    teacher = records[task]
    result = []
    for alias, _ in models:
        run, records = read_run(args.output / alias)
        current = records[task]
        if [row["id"] for row in current] != [row["id"] for row in teacher]:
            raise ValueError(f"unpaired documents: {alias}")
        if any(run[k] != ref[k] for k in ("protocol", "tokenizer_sha256", "data")):
            raise ValueError(f"unpaired evaluation protocol: {alias}")
        row = {
            "name": alias,
            "parameters": run["parameters"],
            "reduction": 1 - run["parameters"] / ref["parameters"],
        }
        rng = np.random.default_rng(20261218)
        if task.startswith("wiki_"):
            tokens = sum(record["tokens"] for record in current)
            nll = sum(record["nll"] for record in current)
            loss = (a["nll"] - b["nll"] for a, b in zip(current, teacher, strict=True))
            ratio = math.exp(sum(loss) / tokens)
            lo, hi = interval(paired_ppl(current, teacher, 10_000, rng))
            row.update(
                documents=len(current),
                tokens=tokens,
                nll_per_token=nll / tokens,
                ppl=math.exp(nll / tokens),
                ppl_ratio=ratio,
                ppl_ratio_ci_lo=lo,
                ppl_ratio_ci_hi=hi,
            )
            print(f"{alias:26s} PPL {row['ppl']:.4f}  ratio {ratio:.4f} [{lo:.4f}, {hi:.4f}]")
        else:
            correct = [record["correct"] for record in current]
            base = [record["correct"] for record in teacher]
            lo, hi = interval(paired_accuracy(correct, base, 10_000, rng))
            delta = 100 * (np.mean(correct) - np.mean(base))
            row.update(
                questions=len(current),
                accuracy=100 * np.mean(correct),
                accuracy_change_pp=delta,
                accuracy_change_ci_lo=lo,
                accuracy_change_ci_hi=hi,
            )
            print(
                f"{alias:26s} accuracy {row['accuracy']:.2f}%  change {delta:+.2f}pp [{lo:+.2f}, {hi:+.2f}]"
            )
        result.append(row)
    with (args.output / "summary.csv").open("w", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(result[0]))
        writer.writeheader()
        writer.writerows(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", required=True, help="NAME=PATH with teacher first")
    parser.add_argument("--data", type=Path, default=Path("data/eval"))
    parser.add_argument("--task", default="wiki_validation")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--context", type=int, default=2048)
    parser.add_argument("--tokens-per-batch", type=int, default=16384)
    parser.add_argument("--logits-chunk", type=int, default=4096)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--fused", action="store_true")
    parser.add_argument("--olmo-layer-rope", action="store_true", help="Use plain sliding-window RoPE and full-layer YaRN")
    args = parser.parse_args()
    if args.task.endswith("train"):
        raise ValueError("provide a held-out task")
    models = [(alias, Path(path)) for spec in args.models for alias, path in [spec.split("=", 1)]]
    if len({alias for alias, _ in models}) != len(models):
        raise ValueError("model aliases must be unique")
    task = args.task
    corpus = json.loads((args.data / "manifest.json").read_text())[task]
    if sha256(args.data / f"{task}.jsonl") != corpus["sha256"]:
        raise ValueError(f"changed evaluation data: {task}")
    tokenizer_path = models[0][1] / "tokenizer.json"
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    prepared = task_inputs(
        args.data,
        task,
        tokenizer,
        {"context_length": args.context},
        {"tokens_per_batch": args.tokens_per_batch},
        None,
    )
    tokenizer_digest = sha256(tokenizer_path)
    for alias, checkpoint in models:
        collect(args, task, corpus, tokenizer_digest, prepared, alias, checkpoint)
    summarize(args, task, models)


if __name__ == "__main__":
    main()
