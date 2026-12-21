"""Run a separately fixed, one-step generation check on GSM8K numeric choices."""

import argparse
from decimal import Decimal
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer

from compression_nll import load_checkpoint
from specialist_transfer_generation import SAMPLE_SALT, corpus, fingerprint
from drydistill.eval_data import sha256
from drydistill.eval_report import interval, paired_accuracy
from drydistill.olmo_rope import olmo_layer_rope
from drydistill.single_probe import dump

LABELS = ("A", "B", "C", "D")
SUFFIX = "</think>\n<answer>\nThe correct option is"


def select(data):
    _, source = corpus("math", data)
    rows = [{"id": f"gsm8k-test-{i:04d}", **json.loads(line)}
            for i, line in enumerate((data / source["file"]).read_text().splitlines())]
    order = sorted(rows, key=lambda task: hashlib.sha256(f"{SAMPLE_SALT}:{task['id']}".encode()).digest())
    return order[48:80], source


def question(task):
    target = Decimal(task["answer"].rsplit("####", 1)[1].strip().replace(",", ""))
    step = max(Decimal(1), (abs(target) / 10).quantize(Decimal(1)))
    offsets = [signed * step for signed in (-4, -3, -2, -1, 1, 2, 3, 4)]
    pool = [target + k for k in offsets if target < 0 or target + k >= 0]
    rng = random.Random(hashlib.sha256(f"gsm8k-choice-v1:{task['id']}".encode()).digest())
    options = [target, *rng.sample(pool, 3)]
    rng.shuffle(options)
    lines = "\n".join(f"{label}. {value.normalize():f}" for label, value in zip(LABELS, options, strict=True))
    return task["question"] + "\n\nChoose the correct numeric answer. Return only its option label.\n" + lines, LABELS[options.index(target)]


def freeze(args, tasks, source):
    spec = json.loads((args.student / "mapping.json").read_text())
    teacher, transfer = fingerprint(args.teacher), fingerprint(args.student)
    if teacher["source.json"] != spec["source_manifest_sha256"] or teacher["tokenizer.json"] != transfer["tokenizer.json"]:
        raise ValueError("Mismatched specialist checkpoints")
    evidence = {
        "dataset": "GSM8K test converted to numeric multiple choice", "source": source,
        "selection": "positions 49 through 80 in original fixed SHA-256 order, disjoint from free-generation samples",
        "distractors": "sample three valid nonzero offsets, ±1 to ±4 times max(1,round(abs(target)/10)); hash-seeded shuffle",
        "tasks": [{"id": t["id"], "prompt_sha256": hashlib.sha256(question(t)[0].encode()).hexdigest(),
                   "target": question(t)[1]} for t in tasks],
        "assistant_prefix": SUFFIX, "allowed_tokens": [" "+label for label in LABELS],
        "protocol": "BF16 one-step constrained greedy, per-layer RoPE, left padded batches of 8",
        "parameters": {"teacher": spec["original_parameters"], "transfer": spec["parameters"]},
        "teacher": teacher, "transfer": transfer,
        "code_sha256": {name: sha256(name) for name in ("scripts/specialist_math_choices.py",
                        "scripts/specialist_transfer_generation.py", "src/drydistill/olmo_rope.py", "scripts/compression_nll.py")},
    }
    path = args.output / "freeze.json"
    if path.exists() and json.loads(path.read_text()) != evidence:
        raise ValueError("Changed frozen one-step math diagnostic")
    if not path.exists():
        dump(path, evidence)
    return evidence


@torch.inference_mode()
def generate(args, tasks, alias, model_path, expected):
    path = args.output / f"{alias}.json"
    if path.exists():
        rows = json.loads(path.read_text())
        if [row["id"] for row in rows] == [task["id"] for task in tasks]:
            return rows
        raise ValueError("Unexpected cached question IDs")
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True, padding_side="left")
    ids = [tokenizer.encode(" "+label, add_special_tokens=False) for label in LABELS]
    if any(len(row) != 1 for row in ids):
        raise ValueError("Need every allowed label to be exactly one token")
    options = torch.tensor([row[0] for row in ids], device=args.device)
    model = load_checkpoint(model_path, args.device)
    if sum(p.numel() for p in model.parameters()) != expected:
        raise ValueError("Unexpected parameter count")
    records = []
    with olmo_layer_rope(model):
        for i in range(0, len(tasks), 8):
            batch = tasks[i:i+8]
            rendered = [
                tokenizer.apply_chat_template([{"role": "user", "content": question(task)[0]}],
                                               tokenize=False, add_generation_prompt=True) + SUFFIX
                for task in batch
            ]
            data = tokenizer(rendered, add_special_tokens=False, padding=True, return_tensors="pt").to(args.device)
            logits = model(**data, logits_to_keep=1, use_cache=False).logits[:, -1].float().index_select(-1, options)
            for task, score in zip(batch, logits.cpu(), strict=True):
                target, pred = question(task)[1], LABELS[int(score.argmax())]
                records.append({"id": task["id"], "target": target, "pred": pred,
                                "logits": score.tolist(), "correct": pred == target})
    dump(path, records)
    print(alias, sum(row["correct"] for row in records), "/", len(records), flush=True)
    return records


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--teacher", type=Path, required=True)
    p.add_argument("--student", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="cuda:6")
    p.add_argument("--freeze-only", action="store_true")
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    tasks, source = select(args.data)
    evidence = freeze(args, tasks, source)
    if args.freeze_only:
        return
    teacher = generate(args, tasks, "teacher", args.teacher, evidence["parameters"]["teacher"])
    transfer = generate(args, tasks, "transfer", args.student, evidence["parameters"]["transfer"])
    a, b = [np.array([row["correct"] for row in rows]) for rows in (teacher, transfer)]
    diff = b.astype(int) - a.astype(int)
    ci = interval(paired_accuracy(b, a, 10_000, np.random.default_rng(20261218)))
    dump(args.output / "summary.json", {
        "dataset": "GSM8K four-way one-step constrained generation", "questions": len(tasks),
        "teacher_pass": int(a.sum()), "transfer_pass": int(b.sum()), "difference_pp": float(100 * diff.mean()),
        "paired_95ci_pp": [float(x) for x in ci], "improved": int((diff > 0).sum()), "regressed": int((diff < 0).sum()),
        "outcomes": [{"id": x["id"], "gold": x["target"], "teacher": x["pred"], "transfer": y["pred"]}
                     for x, y in zip(teacher, transfer, strict=True)],
    })


if __name__ == "__main__":
    main()
