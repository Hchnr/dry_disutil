"""Fixed long-context retrieval probe with one verification code planted in each book."""

import argparse
import gc
import hashlib
import json
import re
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
from compression_nll import fingerprint, load_checkpoint
from tokenizers import Tokenizer
from transformers import DynamicCache

from drydistill.eval_data import sha256
from drydistill.eval_report import interval, paired_accuracy
from drydistill.olmo_rope import olmo_layer_rope
from drydistill.packed_decode import PackedDecodeCache, packed_decoding

PROMPT = "Read the following text and pay attention to the archive entry for the cedar folder.\n\n"
QUESTION = "\n\nWhat is the five-digit verification code for the cedar folder? Answer with the code only.\nAnswer:"
DEPTHS = (0.1, 0.35, 0.65, 0.9)
NUMERIC_CODE = re.compile(r"(?<!\d)\d{5}(?!\d)")


def ordering(record):
    return hashlib.sha256(("drydistill-archive-v1/" + record["id"]).encode()).digest()


def prepare(args):
    if args.tokens < 1024 or args.examples < 4 or args.examples % len(DEPTHS):
        raise ValueError("Need a long prompt and an equal number of examples per insertion depth")
    data = args.data / "wiki_pg19_validation.jsonl"
    expected = json.loads((args.data / "manifest.json").read_text())["wiki_pg19_validation"]["sha256"]
    if sha256(data) != expected:
        raise ValueError("Changed book input")
    tokenizer = Tokenizer.from_file(str(args.tokenizer))

    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False).ids

    prompt, question = encode(PROMPT), encode(QUESTION)
    rows = []
    for record in sorted((json.loads(line) for line in data.read_text().splitlines()), key=ordering):
        digest = ordering(record)
        code = str(10_000 + int.from_bytes(digest[:4]) % 90_000)
        if code in record["text"]:
            continue
        addition = encode(f"\n\nArchive entry: the verification code for the cedar folder is {code}.\n\n")
        book_length = args.tokens - len(prompt) - len(question) - len(addition)
        book = encode(record["text"])[:book_length]
        if len(book) < book_length:
            continue
        fraction = DEPTHS[len(rows) % len(DEPTHS)]
        where = int(fraction * book_length)
        ids = prompt + book[:where] + addition + book[where:] + question
        rows.append(
            {"id": record["id"], "tokens": ids, "code": code, "depth": fraction,
             "start_token": len(prompt) + where}
        )
        if len(rows) == args.examples:
            break
    if len(rows) != args.examples:
        raise ValueError(f"Only {len(rows)} examples have enough tokens")
    args.output.mkdir(parents=True, exist_ok=True)
    payload = args.output / "inputs.jsonl"
    payload.write_text("".join(json.dumps(row) + "\n" for row in rows))
    metadata = {
        "book_sha256": expected, "tokenizer_sha256": sha256(args.tokenizer),
        "inputs_sha256": sha256(payload), "tokens": args.tokens, "examples": args.examples,
        "depths": DEPTHS, "decode_steps": 8,
    }
    (args.output / "protocol.json").write_text(json.dumps(metadata, indent=2) + "\n")


def decode(model, batch, count, packed):
    cache = PackedDecodeCache(model, fuse_norm=True) if packed else DynamicCache(config=model.config)
    current = batch
    outputs = []
    context = packed_decoding(model) if packed else nullcontext()
    with context:
        for _ in range(count):
            logits = model(current, past_key_values=cache, use_cache=True, logits_to_keep=1).logits
            current = logits[:, -1].argmax(dim=-1)[:, None]
            outputs.append(current)
    if packed and not cache.native_calls:
        raise RuntimeError("Packed attention was never used")
    return torch.cat(outputs, dim=-1).tolist()


@torch.inference_mode()
def evaluate(args):
    prepared = args.inputs / "inputs.jsonl"
    protocol = json.loads((args.inputs / "protocol.json").read_text())
    if sha256(prepared) != protocol["inputs_sha256"]:
        raise ValueError("Changed fixed probe")
    rows = [json.loads(line) for line in prepared.read_text().splitlines()]
    if len(rows) != protocol["examples"] or any(len(r["tokens"]) != protocol["tokens"] for r in rows):
        raise ValueError("Mismatched prepared tokens")
    for alias, path in (entry.split("=", 1) for entry in args.models):
        folder = Path(path)
        if sha256(folder / "tokenizer.json") != protocol["tokenizer_sha256"]:
            raise ValueError(f"Incompatible tokenizer: {alias}")
        tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
        model = load_checkpoint(folder, args.device)
        data = torch.tensor([row["tokens"] for row in rows], device=args.device)
        result = []
        for i, batch in enumerate(data.split(args.batch)):
            generations = decode(model, batch, protocol["decode_steps"], args.packed)
            for answer, row in zip(generations, rows[i * args.batch : (i + 1) * args.batch], strict=True):
                text = tokenizer.decode(answer)
                found = NUMERIC_CODE.search(text)
                result.append({
                    "id": row["id"], "depth": row["depth"], "code": row["code"], "answer": text,
                    "correct": found is not None and found[0] == row["code"],
                })
            print(alias, len(result), "/", len(rows), flush=True)
        args.output.mkdir(parents=True, exist_ok=True)
        (args.output / (alias + ".json")).write_text(
            json.dumps({
                "alias": alias, "checkpoint": str(folder), "source": fingerprint(folder),
                "protocol": protocol, "packed": args.packed, "rows": result,
            }, indent=2) + "\n"
        )
        del model, data
        gc.collect()
        torch.cuda.empty_cache()


def report(args):
    ref = json.loads((args.input / (args.reference + ".json")).read_text())
    base = [row["correct"] for row in ref["rows"]]
    output = {}
    for alias in args.models:
        current = json.loads((args.input / (alias + ".json")).read_text())
        if current["protocol"] != ref["protocol"]:
            raise ValueError("Different probe experiment")
        for a, b in zip(current["rows"], ref["rows"], strict=True):
            if (a["id"], a["code"]) != (b["id"], b["code"]):
                raise ValueError("Unpaired retrieval examples")
        scores = [row["correct"] for row in current["rows"]]
        lo, hi = interval(paired_accuracy(scores, base, 10_000, np.random.default_rng(20261218)))
        output[alias] = {
            "correct": sum(scores), "total": len(scores), "relative_to_reference_pp": 100 * (np.mean(scores) - np.mean(base)),
            "paired_interval_pp": [lo, hi],
            "by_depth": {str(d): sum(r["correct"] for r in current["rows"] if r["depth"] == d) for d in DEPTHS},
        }
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output))


def prepare_contrast(args):
    path = args.data / f"{args.task}.jsonl"
    expected = json.loads((args.data / "manifest.json").read_text())[args.task]["sha256"]
    if sha256(path) != expected or args.tokens < 1024 or args.examples < len(DEPTHS) or args.examples % len(DEPTHS):
        raise ValueError("Expected a fixed long-document set and a balanced example count")
    tok = Tokenizer.from_file(str(args.tokenizer))

    def encode(text):
        return tok.encode(text, add_special_tokens=False).ids

    lead = encode("Records copied from the archive:\nRecord 327: 715\nRecord 605: 281\n\n")
    query = "\n\nRecords copied from the archive:\nRecord 812: "
    samples = []
    for row in sorted((json.loads(line) for line in path.read_text().splitlines()), key=ordering):
        digest = ordering(row)
        a = str(100 + int.from_bytes(digest[:4]) % 900)
        b = str(100 + int.from_bytes(digest[4:8]) % 900)
        if a == b:
            continue
        prompt_a, prompt_b = encode(query + a), encode(query + b)
        if prompt_a[:-1] != prompt_b[:-1] or tok.decode([prompt_a[-1]]) != a or tok.decode([prompt_b[-1]]) != b:
            raise ValueError("The scoring alternatives must have an identical token prefix and one distinct final token")
        insert_a, insert_b = (encode(f"\n\nRecord 812: {value}\n\n") for value in (a, b))
        budget = args.tokens - len(lead) - len(insert_a) - len(prompt_a) + 1
        book = encode(row["text"])[:budget]
        if len(book) != budget or len(insert_a) != len(insert_b):
            continue
        depth = DEPTHS[len(samples) % len(DEPTHS)]
        i = int(budget * depth)
        left, right = lead + book[:i], book[i:] + prompt_a[:-1]
        samples.append({
            "id": row["id"], "depth": depth, "first": left + insert_a + right,
            "second": left + insert_b + right, "alternatives": [prompt_a[-1], prompt_b[-1]],
        })
        if len(samples) == args.examples:
            break
    if len(samples) != args.examples:
        raise ValueError(f"Only {len(samples)} long contrast samples")
    args.output.mkdir(parents=True, exist_ok=True)
    data = args.output / "inputs.jsonl"
    data.write_text("".join(json.dumps(row) + "\n" for row in samples))
    (args.output / "protocol.json").write_text(json.dumps({
        "kind": "counterfactual_single_token_margin", "book_sha256": expected,
        "tokenizer_sha256": sha256(args.tokenizer), "input_sha256": sha256(data), "examples": len(samples),
        "tokens": args.tokens, "depths": DEPTHS,
    }, indent=2) + "\n")


@torch.inference_mode()
def evaluate_contrast(args):
    if args.batch < 1:
        raise ValueError("Batch size must be positive")
    data = args.inputs / "inputs.jsonl"
    protocol = json.loads((args.inputs / "protocol.json").read_text())
    rows = [json.loads(line) for line in data.read_text().splitlines()]
    if sha256(data) != protocol["input_sha256"] or len(rows) != protocol["examples"]:
        raise ValueError("Unfrozen counterfactual inputs")
    for alias, path in (spec.split("=", 1) for spec in args.models):
        folder = Path(path)
        if sha256(folder / "tokenizer.json") != protocol["tokenizer_sha256"]:
            raise ValueError("Incompatible tokenizer")
        model = load_checkpoint(folder, args.device)
        predictions = []
        for i in range(0, len(rows), args.batch):
            batch = rows[i : i + args.batch]
            inputs = torch.tensor(
                [r[side] for r in batch for side in ("first", "second")], device=args.device,
            )
            alternatives = torch.tensor([r["alternatives"] for r in batch], device=args.device)
            with olmo_layer_rope(model, enabled=args.olmo_layer_rope):
                logits = model(inputs, use_cache=False, logits_to_keep=1).logits[:, 0].float()
            scores = logits.gather(1, alternatives.repeat_interleave(2, dim=0)).view(len(batch), 2, 2)
            raw = (scores[..., 0] - scores[..., 1]).tolist()
            for r, (a, b) in zip(batch, raw, strict=True):
                predictions.append(
                    {"id": r["id"], "depth": r["depth"], "margin_first": a, "margin_second": b, "contrast": a - b}
                )
            print(alias, len(predictions), "/", len(rows), flush=True)
        result = {
            "protocol": protocol, "source": fingerprint(folder), "model": str(folder), "rows": predictions,
            "olmo_layer_rope": args.olmo_layer_rope,
            "mean_contrast": float(np.mean([r["contrast"] for r in predictions])),
            "positive_contrasts": sum(r["contrast"] > 0 for r in predictions),
        }
        args.output.mkdir(parents=True, exist_ok=True)
        (args.output / (alias + ".json")).write_text(json.dumps(result, indent=2) + "\n")
        del model
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True)
    setup = sub.add_parser("prepare")
    setup.add_argument("--data", type=Path, default=Path("data/pg19_long"))
    setup.add_argument("--tokenizer", type=Path, required=True)
    setup.add_argument("--output", type=Path, required=True)
    setup.add_argument("--tokens", type=int, default=8192)
    setup.add_argument("--examples", type=int, default=32)
    setup.set_defaults(function=prepare)
    run = sub.add_parser("evaluate")
    run.add_argument("--inputs", type=Path, required=True)
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--models", nargs="+", required=True)
    run.add_argument("--device", default="cuda:2")
    run.add_argument("--batch", type=int, default=2)
    run.add_argument("--packed", action="store_true")
    run.set_defaults(function=evaluate)
    compare = sub.add_parser("report")
    compare.add_argument("--input", type=Path, required=True)
    compare.add_argument("--reference", default="teacher")
    compare.add_argument("--models", nargs="+", required=True)
    compare.add_argument("--output", type=Path, required=True)
    compare.set_defaults(function=report)
    contrast_setup = sub.add_parser("prepare-contrast")
    contrast_setup.add_argument("--data", type=Path, required=True)
    contrast_setup.add_argument("--task", default="wiki_pg19_test")
    contrast_setup.add_argument("--tokenizer", type=Path, required=True)
    contrast_setup.add_argument("--output", type=Path, required=True)
    contrast_setup.add_argument("--tokens", type=int, default=8192)
    contrast_setup.add_argument("--examples", type=int, default=32)
    contrast_setup.set_defaults(function=prepare_contrast)
    contrast_eval = sub.add_parser("contrast")
    contrast_eval.add_argument("--inputs", type=Path, required=True)
    contrast_eval.add_argument("--output", type=Path, required=True)
    contrast_eval.add_argument("--models", nargs="+", required=True)
    contrast_eval.add_argument("--device", default="cuda:4")
    contrast_eval.add_argument("--batch", type=int, default=2)
    contrast_eval.add_argument("--olmo-layer-rope", action="store_true")
    contrast_eval.set_defaults(function=evaluate_contrast)
    config = parser.parse_args()
    config.function(config)
