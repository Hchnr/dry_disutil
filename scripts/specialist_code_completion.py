"""Run a frozen HumanEval function-prefix continuation diagnostic."""

import argparse
import ast
import gc
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer

from compression_nll import load_checkpoint
from specialist_transfer_generation import SAMPLE_SALT, corpus, fingerprint, grade, read_saved
from drydistill.eval_data import sha256
from drydistill.eval_report import interval, paired_accuracy
from drydistill.eval_run import save
from drydistill.olmo_rope import olmo_layer_rope
from drydistill.single_probe import dump

START = 48
COUNT = 8
CAP = 256
INTRO = "Complete this Python function. Continue from the specified signature and docstring."
ANSWER_PREFIX = "</think>\n<answer>\n```python\n"
STOP_TAGS = ("</answer>", "<|im_end|>", "<|endoftext|>")


def selected(data):
    _, source = corpus("code", data)
    raw = gzip.decompress((data / source["file"]).read_bytes()).decode()
    tasks = [json.loads(line) for line in raw.splitlines()]
    for task in tasks:
        task["id"] = task["task_id"]
    order = sorted(tasks, key=lambda task: hashlib.sha256(f"{SAMPLE_SALT}:{task['id']}".encode()).digest())
    return order[START:START+COUNT], source


def lock(args, tasks, source):
    spec = json.loads((args.student / "mapping.json").read_text())
    teacher, transfer = fingerprint(args.teacher), fingerprint(args.student)
    if teacher["source.json"] != spec["source_manifest_sha256"]:
        raise ValueError("Teacher differs from the mask-transfer source")
    for name in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
        if teacher[name] != transfer[name]:
            raise ValueError("Different generation tokenizer or template")
    manifest = {
        "source": source, "selection": "positions 49 to 56 of the existing hash order",
        "ordered_tasks": [task["id"] for task in tasks],
        "prompts_sha256": [hashlib.sha256(task["prompt"].encode()).hexdigest() for task in tasks],
        "native_chat_user": INTRO, "assistant_prefill": ANSWER_PREFIX,
        "evaluation": "complete the official function prefix; retain the longest complete Python line prefix before a closing fence; official assertions",
        "max_new_tokens": CAP, "batch": COUNT, "stop_tags": list(STOP_TAGS), "generation": "BF16 greedy, cache, per-layer RoPE",
        "parameters": {"teacher": spec["original_parameters"], "transfer": spec["parameters"]},
        "teacher": teacher, "transfer": transfer,
        "code_hash": {name: sha256(name) for name in ("scripts/specialist_code_completion.py",
                      "scripts/specialist_transfer_generation.py", "scripts/humaneval_sandbox.py",
                      "src/drydistill/olmo_rope.py", "scripts/compression_nll.py")},
    }
    path = args.output / "freeze.json"
    if path.exists() and json.loads(path.read_text()) != manifest:
        raise ValueError("Changed frozen function-prefix diagnostic")
    if not path.exists():
        dump(path, manifest)
    return manifest


def extract(task, generated):
    suffix = generated.split("```", 1)[0]
    lines = suffix.splitlines(keepends=True)
    for last in range(len(lines), -1, -1):
        candidate = task["prompt"] + "".join(lines[:last])
        try:
            ast.parse(candidate)
        except SyntaxError:
            continue
        return "<answer>\n```python\n" + candidate + "\n```\n</answer>"
    return ""


@torch.inference_mode()
def generate(args, tasks, alias, path, parameters):
    raw = args.output / f"{alias}.jsonl"
    rows = read_saved(raw, tasks)
    if len(rows) == len(tasks):
        return rows
    if rows:
        raise ValueError("Expected one full atomic generation batch")
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, padding_side="left")
    vocab = tokenizer.get_vocab()
    stop_ids = [vocab[token] for token in STOP_TAGS]
    model = load_checkpoint(path, args.device)
    if sum(p.numel() for p in model.parameters()) != parameters:
        raise ValueError("Wrong parameter count for code continuation")
    chat = tokenizer.apply_chat_template([{"role": "user", "content": INTRO}],
                                         tokenize=False, add_generation_prompt=True)
    batch = tokenizer([chat + ANSWER_PREFIX + task["prompt"] for task in tasks], padding=True,
                      add_special_tokens=False, return_tensors="pt").to(args.device)
    with olmo_layer_rope(model):
        output = model.generate(**batch, max_new_tokens=CAP, do_sample=False, num_beams=1, use_cache=True,
                                eos_token_id=stop_ids, pad_token_id=tokenizer.pad_token_id)
    for task, sequence in zip(tasks, output[:, batch.input_ids.shape[1]:], strict=True):
        ids = sequence.tolist()
        stop = next((i for i, value in enumerate(ids) if value in stop_ids), len(ids))
        decoded = tokenizer.decode(ids[:stop], skip_special_tokens=False)
        rows.append({"id": task["id"], "completion": extract(task, decoded), "raw_continuation": decoded,
                     "generated_tokens": stop, "hit_limit": stop == CAP})
    save(raw, rows, lines=True)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    print(alias, len(rows), "generated", flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher", type=Path, required=True)
    parser.add_argument("--student", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:1")
    parser.add_argument("--freeze-only", action="store_true")
    args = parser.parse_args()
    args.domain = "code"
    args.output.mkdir(parents=True, exist_ok=True)
    tasks, source = selected(args.data)
    meta = lock(args, tasks, source)
    if args.freeze_only:
        return
    baseline = generate(args, tasks, "teacher", args.teacher, meta["parameters"]["teacher"])
    transfer = generate(args, tasks, "transfer", args.student, meta["parameters"]["transfer"])
    l, r = grade(args, tasks, baseline), grade(args, tasks, transfer)
    a, b = np.array(l) == "pass", np.array(r) == "pass"
    diff = b.astype(int) - a.astype(int)
    band = interval(paired_accuracy(b, a, 10_000, np.random.default_rng(20261218)))
    dump(args.output / "summary.json", {
        "domain": "HumanEval function-prefix continuation", "questions": len(tasks),
        "teacher_pass": int(a.sum()), "transfer_pass": int(b.sum()), "difference_pp": float(100 * diff.mean()),
        "paired_95ci_pp": [float(x) for x in band], "improved": int((diff == 1).sum()), "regressed": int((diff == -1).sum()),
        "teacher_hard_token_cap": sum(row["hit_limit"] for row in baseline),
        "transfer_hard_token_cap": sum(row["hit_limit"] for row in transfer),
        "outcomes": [{"id": task["id"], "teacher": before, "transfer": after,
                      "identical_completion": x["completion"] == y["completion"]}
                     for task, before, after, x, y in zip(tasks, l, r, baseline, transfer, strict=True)],
    })


if __name__ == "__main__":
    main()
