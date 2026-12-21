"""Compare the selected vocabulary student to its dense teacher on long raw UTF-8 spans."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from compression_nll import load_checkpoint
from long_book_nll import collect
from olmo_bpe_weight_trim import compare, source_plan
from report_query_frontier import save as save_table
from score_olmo_reserved_bpe import verify_primary
from tokenizers import Tokenizer

from drydistill.eval_data import read_jsonl, sha256
from drydistill.eval_score import batches, wiki_windows
from drydistill.olmo_rope import olmo_layer_rope
from drydistill.single_probe import dump

REPORT = Path("reports/query_compact/olmo3_bpe_joint_frontier/long_pg19")


def book_spans(plan):
    models = plan["models"]
    tokenizers = {name: Tokenizer.from_file(str(Path(spec["path"]) / "tokenizer.json"))
                  for name, spec in models.items()}
    student_path = Path(models["student"]["path"])
    retained = json.loads((student_path / "mapping.json").read_text())["student_to_teacher_ids"]
    excluded = set(plan["exclude_books"])
    spans = {}
    for row in read_jsonl(Path(plan["data"])):
        key = row["id"]
        if key in excluded:
            continue
        raw = row["text"].encode("utf-8")
        for limit in range(plan["byte_limit"], 0, -plan["byte_decrement"]):
            text = raw[:limit].decode("utf-8", errors="ignore")
            ids = {name: tokenizer.encode(text, add_special_tokens=False).ids for name, tokenizer in tokenizers.items()}
            if max(map(len, ids.values())) + 1 <= plan["context"]:
                break
        else:
            raise ValueError(f"No byte-identical context fits for {key}")
        if any(tokenizers[name].decode(value, skip_special_tokens=False) != text for name, value in ids.items()):
            raise ValueError(f"Inexact UTF-8 reconstruction for {key}")
        normalized = text.encode("utf-8")
        spans[key] = {"input_sha256": hashlib.sha256(normalized).hexdigest(), "bytes": len(normalized), "ids": ids,
                      "changed": [retained[token] for token in ids["student"]] != ids["teacher"]}
    if len(spans) != plan["documents"]:
        raise ValueError("Long-context document count changed")
    return spans


@torch.inference_mode()
def measure(args, plan):
    verify_primary(plan)
    spec = plan["models"][args.arm]
    target = Path(spec["path"])
    if any(sha256(target / file) != digest for file, digest in spec["weights"].items()):
        raise ValueError("Frozen checkpoint changed")
    spans = book_spans(plan)
    config = json.loads((target / "config.json").read_text())
    prepared = list(batches([next(wiki_windows(key, [config["eos_token_id"], *doc["ids"][args.arm]], plan["context"]))
                             for key, doc in spans.items()], plan["context"]))
    model = load_checkpoint(target, args.device)
    if sum(p.numel() for p in model.parameters()) != spec["parameters"]:
        raise ValueError("Unexpected physical parameter count")
    with olmo_layer_rope(model):
        rows = collect(model, prepared, 2048, args.device)
    expected = [(key, len(spans[key]["ids"][args.arm])) for key in sorted(spans)]
    if [(row["id"], row["tokens"]) for row in rows] != expected:
        raise ValueError("Unexpected number of target positions")
    dump(args.plan.parent / f"{args.arm}.json", {"plan_sha256": sha256(args.plan), "rows": [
         {**row, **{key: value for key, value in spans[row["id"]].items() if key != "ids"}} for row in rows]})
    print(args.arm, len(rows), sum(row["tokens"] for row in rows), flush=True)


def summarize(args, plan):
    verify_primary(plan)
    data = {arm: json.loads((args.plan.parent / f"{arm}.json").read_text()) for arm in plan["models"]}
    if any(run["plan_sha256"] != sha256(args.plan) for run in data.values()):
        raise ValueError("Paired long-context scores have different protocols")
    student, teacher = (data[arm]["rows"] for arm in ("student", "teacher"))
    for a, b in zip(student, teacher, strict=True):
        if a["input_sha256"] != b["input_sha256"]:
            raise ValueError("The two checkpoints did not score identical long text")
    bpb, change, low, high = compare(student, teacher)
    save_table(args.plan.parent / "per_document.csv", [{"name": name, **row}
               for name, source in data.items() for row in source["rows"]])
    summary = {"teacher_bits_per_byte": bpb / (1 + change / 100), "student_bits_per_byte": bpb,
               "change_percent": change, "lower": low, "upper": high, "local_pass": high <= 2,
               "documents": len(student), "changed_tokenization": sum(row["changed"] for row in student),
               "documents_over_4096_tokens": {arm: sum(row["tokens"] > 4096 for row in run["rows"])
                                               for arm, run in data.items()},
               "target_tokens": {arm: sum(row["tokens"] for row in run["rows"]) for arm, run in data.items()}}
    dump(args.plan.parent / "summary.json", summary)
    print(summary, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=REPORT / "plan.json")
    parser.add_argument("--arm", choices=("teacher", "student"))
    parser.add_argument("--device", default="cuda:2")
    args = parser.parse_args()
    plan = source_plan(args.plan)
    (measure if args.arm else summarize)(args, plan)
