"""Measure a matched ten-token reasoning prefill on fixed layer-graft checkpoints."""

import argparse
import gc
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from compression_nll import load_checkpoint
from tokenizers import Tokenizer

from drydistill.eval_data import sha256
from drydistill.generation import early_stop, load_rows, prompt, score
from drydistill.olmo_decode import Decoder, decoder_layer_rope

GRAFT = Path("/tmp/dry_disutil_20261218/ifeval_layer_graft/code-if-graft-contiguous")
ORIGINAL = Path("results/ifeval_fusion/anchor_layer_rope/results/generation")
GRAFT_RESULTS = Path("results/ifeval_fusion/layer_graft/results/generation")
PATHS = {"olmo-code": Path("data/models/olmo-code"), "olmo-if": Path("data/models/olmo-if"),
         "code-if-graft-contiguous": GRAFT}
PREFILLS = {
    "original": "",
    "neutral": "\nHere is my response to the mathematical question.\n",
    "reason": "\nLet's work through the calculations.\nFirst,",
}
TRANSFER_COUNT = 128
TRANSFER_SALT = "graft-math-prefill-transfer-v1/"


def archive(name, path, config):
    group = GRAFT_RESULTS if path == GRAFT else ORIGINAL
    logs = group / name
    meta = json.loads((logs / "diag.config.json").read_text())
    done = json.loads((logs / "diag.done.json").read_text())
    model = path / ("fusion.json" if path == GRAFT else "source.json")
    digest = sha256(logs / "diag.jsonl")
    if meta["config"] != config or meta["model_hash"] != sha256(model) or done["sha256"] != digest:
        raise ValueError(f"Original comparison protocol changed for {name}")
    rows = [row for line in (logs / "diag.jsonl").read_text().splitlines()
            if (row := json.loads(line))["task"] == "gsm_diag"]
    return rows, {"checkpoint": str(path), "checkpoint_manifest_sha256": meta["model_hash"],
                  "original_jsonl_sha256": digest}


def fixed_items(rows, cfg, tokenizer, suffix):
    items = []
    for row in rows:
        text, limit = prompt(row, cfg)
        ids = tokenizer.encode(text, add_special_tokens=False).ids
        items.append((row, ids + suffix, limit - len(suffix)))
    return sorted(items, key=lambda item: len(item[1]))


def paired_delta(reference, candidate):
    values = np.asarray(candidate) - reference
    rng = np.random.default_rng(20261218)
    draws = rng.choice(values, size=(10_000, len(values))).mean(-1)
    lo, hi = np.percentile(100 * draws, [2.5, 97.5])
    return {"difference_pp": 100 * float(values.mean()), "paired_95_lower_pp": float(lo),
            "paired_95_upper_pp": float(hi)}


def summarize(logs, original):
    by_id = {row["id"]: row for row in logs}
    if set(by_id) != {row["id"] for row in original} or len(logs) != len(by_id):
        raise ValueError("Prefill outcomes do not cover the same original questions")
    matched = [by_id[row["id"]] for row in original]
    counts = np.asarray([row["tokens"] for row in matched])
    return {"questions": len(logs), "correct": sum(row["correct"] for row in logs),
            "median_generated_tokens": float(np.median(counts)), "generated_8_or_less": int((counts <= 8).sum()),
            "length_limit": sum(row["finish"] == "length" for row in logs),
            "same_result_and_text_as_baseline": sum(
                (a["correct"], a["text"]) == (b["correct"], b["text"]) for a, b in zip(matched, original, strict=True)
            ),
            **paired_delta([row["correct"] for row in original], [row["correct"] for row in matched])}


def questions(confirm, manifest):
    task = "gsm8k" if confirm else "gsm_diag"
    table = Path(f"data/diagnostics/{task}.jsonl")
    if sha256(table) != manifest[table.name]:
        raise ValueError(f"Original GSM8K dataset changed: {task}")
    rows = load_rows(task)
    if not confirm:
        return task, rows
    candidates = sorted(rows, key=lambda row: hashlib.sha256((TRANSFER_SALT + row["id"]).encode()).digest())
    diagnostic = {" ".join(row["question"].casefold().split()) for row in load_rows("gsm_diag")}
    transfer = candidates[:TRANSFER_COUNT]
    if len(transfer) != TRANSFER_COUNT or any(" ".join(row["question"].casefold().split()) in diagnostic
                                           for row in transfer):
        raise ValueError("Math transfer cohort is incomplete or overlaps the diagnostic prompts")
    return task, transfer


@torch.inference_mode()
def run(args):
    cfg = json.loads(Path("configs/generation.json").read_text())
    manifest = json.loads(Path("data/diagnostics/manifest.json").read_text())
    tokenizer = Tokenizer.from_file(cfg["tokenizer"])
    suffixes = {name: tokenizer.encode(text, add_special_tokens=False).ids for name, text in PREFILLS.items()}
    if len(suffixes["reason"]) != 10 or len(suffixes["neutral"]) != 10:
        raise ValueError("The continuation prefixes must be matched at ten tokens")
    task, rows = questions(args.confirm_math, manifest)
    archives = {name: archive(name, PATHS[name], cfg) for name in args.models}
    plan = {"task": task, "input_sha256": manifest[task + ".jsonl"], "ids": [row["id"] for row in rows],
            "cohort_selection": TRANSFER_SALT if args.confirm_math else "all pinned diagnostic items",
            "tokenizer_sha256": sha256(cfg["tokenizer"]),
            "original_generation_config_sha256": sha256("configs/generation.json"),
            "prefills": PREFILLS, "pretokenized_prefill_ids": suffixes, "fixed_total_completion_tokens": cfg["math"]["max_new"],
            "reply_scoring": "Only model-generated tokens, original GSM8K parser and stop rule",
            "model_receipts": {name: metadata for name, (_, metadata) in archives.items()}}
    args.output.mkdir(parents=True, exist_ok=False)
    protocol = args.output / "protocol.json"
    protocol.write_text(json.dumps(plan, indent=2)+"\n")
    results, by_model = {}, {}
    for name, (original, _) in archives.items():
        model = load_checkpoint(PATHS[name], args.device)
        with decoder_layer_rope():
            decoder = Decoder(model, batch=cfg["batch_size"], context=cfg["cache_length"])
        for label, suffix in suffixes.items():
            answers = [{"id": row["id"], "text": text, "tokens": count, "finish": finish, **score(row, text)}
                       for row, text, count, finish in decoder.generate(
                           fixed_items(rows, cfg, tokenizer, suffix), cfg["stops"], tokenizer, early_stop
                       )]
            if label == "original":
                detail = summarize(answers, answers if args.confirm_math else original)
                measured = answers
            else:
                detail = summarize(answers, measured)
            if label == "neutral":
                neutral = answers
            elif label == "reason":
                reason_by_id = {row["id"]: row["correct"] for row in answers}
                by_model[name] = reason_by_id
                detail["vs_length_matched_neutral"] = paired_delta(
                    [row["correct"] for row in neutral], [reason_by_id[row["id"]] for row in neutral]
                )
            path = args.output / (name + "_" + label + ".jsonl")
            path.write_text("".join(json.dumps(row, ensure_ascii=False)+"\n" for row in answers), encoding="utf-8")
            detail["answer_sha256"] = sha256(path)
            key = name + "/" + label
            results[key] = detail
            print(key, json.dumps(detail), flush=True)
        del decoder, model
        gc.collect()
        torch.cuda.empty_cache()
    comparisons = {}
    name = "code-if-graft-contiguous"
    if name in by_model:
        for opponent in sorted(set(by_model) - {name}):
            ids = plan["ids"]
            comparisons[opponent] = paired_delta([by_model[opponent][i] for i in ids], [by_model[name][i] for i in ids])
    (args.output / "summary.json").write_text(json.dumps({
        "protocol_sha256": sha256(protocol), "results": results, "graft_vs_each_teacher_with_reason_prefill": comparisons
    }, indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--models", choices=list(PATHS), nargs="+", default=list(PATHS))
    parser.add_argument("--device", default="cuda:7")
    parser.add_argument("--confirm-math", action="store_true", help="Probe a disjoint hash-selected GSM8K test subset")
    run(parser.parse_args())
