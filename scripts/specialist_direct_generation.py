"""Freeze and run a second, disjoint specialist diagnostic with direct answers."""

import argparse
import gc
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer

from compression_nll import load_checkpoint
from specialist_transfer_generation import REPOS, SAMPLE_SALT, corpus, fingerprint, grade, read_saved
from drydistill.eval_data import sha256
from drydistill.eval_report import interval, paired_accuracy
from drydistill.eval_run import save
from drydistill.olmo_rope import olmo_layer_rope
from drydistill.single_probe import dump

SAMPLE_SIZE = 16
BATCH = 8
CAP = {"math": 64, "code": 512}
SUFFIX = "</think>\n<answer>\n"
STOPS = ("</answer>", "<|im_end|>", "<|endoftext|>")


def tasks_and_source(domain, data):
    first, source = corpus(domain, data)
    raw = (data / source["file"]).read_bytes()
    text = gzip.decompress(raw).decode() if domain == "code" else raw.decode()
    tasks = [json.loads(line) for line in text.splitlines()]
    for i, row in enumerate(tasks):
        row["id"] = row["task_id"] if domain == "code" else f"gsm8k-test-{i:04d}"
    order = sorted(tasks, key=lambda row: hashlib.sha256(f"{SAMPLE_SALT}:{row['id']}".encode()).digest())
    chosen = order[len(first):len(first) + SAMPLE_SIZE]
    assert not ({row["id"] for row in chosen} & {row["id"] for row in first})
    return chosen, source


def user_prompt(domain, task):
    if domain == "math":
        return task["question"] + "\n\nReturn the final number only, without explanation."
    return ("Implement the Python function described below. Return the complete Python code only, "
            "with the requested function name.\n\n" + task["prompt"])


def lock(args, tasks, source):
    teacher, student = fingerprint(args.teacher), fingerprint(args.student)
    expected = json.loads((args.student / "mapping.json").read_text())
    if teacher["source.json"] != expected["source_manifest_sha256"]:
        raise ValueError("Incorrect specialist teacher")
    for name in ("tokenizer.json", "chat_template.jinja", "tokenizer_config.json"):
        if teacher[name] != student[name]:
            raise ValueError(f"Specialist and transfer differ in {name}")
    manifest = {
        "domain": args.domain, "source": source, "selection": "positions 33 through 48 in the original hash order",
        "salt": SAMPLE_SALT, "tasks": [
            {"id": row["id"], "user_prompt_sha256": hashlib.sha256(user_prompt(args.domain, row).encode()).hexdigest()}
            for row in tasks
        ],
        "native_chat_suffix": SUFFIX, "stops": STOPS, "batch": BATCH, "max_new_tokens": CAP[args.domain],
        "decoding": "BF16 deterministic greedy; original chat template followed by explicit end-thinking and answer prefix",
        "rope": "default sliding, checkpoint YaRN full",
        "grading": "existing specialist graders; answer ends at stop token or frozen cap",
        "parameters": {"teacher": expected["original_parameters"], "transfer": expected["parameters"]},
        "teacher": teacher, "transfer": student,
        "code": {name: sha256(name) for name in ("scripts/specialist_direct_generation.py",
                  "scripts/specialist_transfer_generation.py", "scripts/humaneval_sandbox.py",
                  "src/drydistill/olmo_rope.py", "scripts/compression_nll.py")},
    }
    # JSON has arrays, not Python tuples.
    manifest["stops"] = list(STOPS)
    path = args.output / "freeze.json"
    if path.exists() and json.loads(path.read_text()) != manifest:
        raise ValueError("Attempted to change the fixed direct-answer protocol")
    if not path.exists():
        dump(path, manifest)
    return manifest


@torch.inference_mode()
def generate(args, tasks, alias, path, parameters):
    raw = args.output / f"{alias}.jsonl"
    rows = read_saved(raw, tasks)
    if len(rows) == len(tasks):
        return rows
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, padding_side="left")
    vocab = tokenizer.get_vocab()
    if any(token not in vocab for token in STOPS):
        raise ValueError("A preregistered stop token is unavailable")
    stop_ids = [vocab[token] for token in STOPS]
    model = load_checkpoint(path, args.device)
    if sum(p.numel() for p in model.parameters()) != parameters:
        raise ValueError("Wrong specialist parameter count for generation")
    with olmo_layer_rope(model):
        for offset in range(len(rows), len(tasks), BATCH):
            batch = tasks[offset:offset+BATCH]
            rendered = [
                tokenizer.apply_chat_template([{"role": "user", "content": user_prompt(args.domain, task)}],
                                               tokenize=False, add_generation_prompt=True) + SUFFIX
                for task in batch
            ]
            data = tokenizer(rendered, padding=True, add_special_tokens=False, return_tensors="pt").to(args.device)
            output = model.generate(**data, max_new_tokens=CAP[args.domain], do_sample=False, num_beams=1,
                                    use_cache=True, eos_token_id=stop_ids, pad_token_id=tokenizer.pad_token_id)
            for task, sequence in zip(batch, output[:, data.input_ids.shape[1]:], strict=True):
                ids = sequence.tolist()
                stop = next((i for i, tok in enumerate(ids) if tok in stop_ids), len(ids))
                text = tokenizer.decode(ids[:stop], skip_special_tokens=False)
                rows.append({"id": task["id"], "completion": "<answer>" + text + "</answer>",
                             "generated_tokens": stop, "hit_limit": stop == CAP[args.domain]})
            save(raw, rows, lines=True)
            print(args.domain, "direct", alias, len(rows), "/", len(tasks), flush=True)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--domain", choices=("code", "math"), required=True)
    parser.add_argument("--teacher", type=Path, required=True)
    parser.add_argument("--student", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--freeze-only", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    tasks, source = tasks_and_source(args.domain, args.data)
    manifest = lock(args, tasks, source)
    if args.freeze_only:
        return
    reference = generate(args, tasks, "teacher", args.teacher, manifest["parameters"]["teacher"])
    compact = generate(args, tasks, "transfer", args.student, manifest["parameters"]["transfer"])
    outcomes = grade(args, tasks, reference), grade(args, tasks, compact)
    a, b = [np.array(result) == "pass" for result in outcomes]
    diff = b.astype(int) - a.astype(int)
    band = interval(paired_accuracy(b, a, 10_000, np.random.default_rng(20261218)))
    dump(args.output / "summary.json", {
        "domain": args.domain, "questions": len(tasks), "teacher_pass": int(a.sum()), "transfer_pass": int(b.sum()),
        "difference_pp": float(100 * diff.mean()), "paired_95ci_pp": [float(value) for value in band],
        "improved": int((diff == 1).sum()), "regressed": int((diff == -1).sum()),
        "teacher_hard_token_cap": sum(row["hit_limit"] for row in reference),
        "transfer_hard_token_cap": sum(row["hit_limit"] for row in compact),
        "outcomes": [{"id": row["id"], "teacher": left, "transfer": right,
                      "identical_completion": before["completion"] == after["completion"]}
                     for row, left, right, before, after in zip(tasks, *outcomes, reference, compact, strict=True)],
    })


if __name__ == "__main__":
    main()
