"""Freeze, generate and grade paired OLMo specialist holdout diagnostics."""

import argparse
import gc
import gzip
import hashlib
import json
import re
import tempfile
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal, InvalidOperation
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer

from compression_nll import load_checkpoint
from humaneval_sandbox import check_candidate
from drydistill.eval_data import sha256
from drydistill.eval_report import interval, paired_accuracy
from drydistill.eval_run import save
from drydistill.olmo_rope import olmo_layer_rope
from drydistill.single_probe import dump

REPOS = {"math": "openai/grade-school-math", "code": "openai/human-eval"}
SOURCE_REVISIONS = {
    "math": "3101c7d5072418e28b9008a6636bde82a006892c",
    "code": "b9453e8f1865df0a0057a1383767caa400acfbcf",
}
DATASETS = {"math": "GSM8K test", "code": "HumanEval"}
SAMPLE_SALT = "olmo-frozen-qk-specialist-holdout-v1"
SAMPLE_SIZE = 32
BATCH = 8
MAX_NEW = 1024
NUMBER = r"[-+]?(?:\d[\d,]*(?:\.\d+)?|\.\d+)"


def corpus(domain, data):
    source = json.loads((data / "sources.json").read_text())[REPOS[domain]]
    path = data / source["file"]
    if source["revision"] != SOURCE_REVISIONS[domain] or sha256(path) != source["sha256"]:
        raise ValueError(f"Holdout source changed for {domain}")
    text = gzip.decompress(path.read_bytes()).decode() if path.suffix == ".gz" else path.read_text()
    rows = [json.loads(line) for line in text.splitlines()]
    for i, row in enumerate(rows):
        row["id"] = row["task_id"] if domain == "code" else f"gsm8k-test-{i:04d}"
    order = sorted(rows, key=lambda row: hashlib.sha256(f"{SAMPLE_SALT}:{row['id']}".encode()).digest())
    return order[:SAMPLE_SIZE], source


def prompt(domain, row):
    if domain == "math":
        return (row["question"] + "\n\nSolve the problem. After the reasoning, put the final number "
                "inside <answer> and </answer>.")
    return ("Implement the Python function described below. Put the complete solution inside "
            "<answer> and </answer>, using a Python code block. Keep the requested function name.\n\n"
            + row["prompt"])


def fingerprint(model):
    files = ("config.json", "tokenizer.json", "chat_template.jinja",
             "special_tokens_map.json", "tokenizer_config.json", "generation_config.json", "source.json", "mapping.json")
    return {name: sha256(model / name) for name in files if (model / name).exists()}


def freeze(args, tasks, source):
    spec = json.loads((args.student / "mapping.json").read_text())
    if spec["source_manifest_sha256"] != sha256(args.teacher / "source.json"):
        raise ValueError("These checkpoints do not share the specialist teacher")
    teacher, student = fingerprint(args.teacher), fingerprint(args.student)
    for key in ("tokenizer.json", "chat_template.jinja", "special_tokens_map.json", "tokenizer_config.json", "generation_config.json"):
        if teacher.get(key) != student.get(key):
            raise ValueError(f"Student generation would use a different {key}")
    details = {
        "domain": args.domain, "dataset": DATASETS[args.domain], "source": source,
        "selection_salt": SAMPLE_SALT, "selection": "first 32 IDs in increasing SHA-256(salt + ':' + ID) order",
        "tasks": [{"id": row["id"], "prompt_sha256": hashlib.sha256(prompt(args.domain, row).encode()).hexdigest()} for row in tasks],
        "math_parsing": "last complete answer tag, otherwise final boxed numeric answer after thinking; exact Decimal equality",
        "code_parsing": "last complete answer tag or text following the closing think tag; last Python fence or entire answer; official tests in empty-root network namespace with seccomp and time/memory limits",
        "protocol": {"seed": 20261218, "model_precision": "bfloat16", "batch": BATCH,
                     "max_new_tokens": MAX_NEW, "do_sample": False, "num_beams": 1, "use_cache": True,
                     "padding_side": "left", "rope": "default sliding, checkpoint YaRN full"},
        "parameters": {"teacher": spec["original_parameters"], "student": spec["parameters"]},
        "fingerprints": {"teacher": teacher, "transfer": student},
        "sha256": {name: sha256(name) for name in ("scripts/specialist_transfer_generation.py",
                   "scripts/humaneval_sandbox.py", "src/drydistill/olmo_rope.py", "scripts/compression_nll.py")},
    }
    path = args.output / "freeze.json"
    if path.exists() and json.loads(path.read_text()) != details:
        raise ValueError(f"Changed frozen diagnostics: {path}")
    if not path.exists():
        dump(path, details)


def extract_answer(text):
    answers = re.findall(r"<answer>(.*?)</answer>", text, re.DOTALL)
    if answers:
        return answers[-1].strip(), True
    return text.rsplit("</think>", 1)[-1].split("<|im_end|>", 1)[0].strip(), False


def math_prediction(text):
    body, tagged = extract_answer(text)
    boxed = re.findall(r"\\boxed\s*\{\s*(" + NUMBER + r")\s*\}", body)
    if boxed:
        return boxed[-1]
    if tagged:
        plain = re.fullmatch(r"\$?\s*(" + NUMBER + r")\s*[.!]?\s*\$?", body)
        return plain.group(1) if plain else None
    return None


def code_prediction(text):
    body, _ = extract_answer(text)
    code = re.findall(r"```(?:python|py)?[\t ]*\n(.*?)```", body, re.DOTALL | re.IGNORECASE)
    return code[-1].strip() if code else body


def score_math(task, text):
    actual = math_prediction(text)
    if actual is None:
        return "no_answer"
    expected = task["answer"].rsplit("####", 1)[1].strip()
    try:
        return "pass" if Decimal(actual.replace(",", "")) == Decimal(expected.replace(",", "")) else "failed"
    except InvalidOperation:
        return "no_answer"


def read_saved(path, tasks):
    rows = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
    if [row["id"] for row in rows] != [row["id"] for row in tasks[:len(rows)]]:
        raise ValueError(f"Unexpected output order in {path}")
    return rows


@torch.inference_mode()
def generate(args, tasks, model_path, alias):
    path = args.output / f"{alias}.jsonl"
    rows = read_saved(path, tasks)
    if len(rows) == len(tasks):
        return rows
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True, padding_side="left")
    model = load_checkpoint(model_path, args.device)
    expected = json.loads((args.output / "freeze.json").read_text())["parameters"]
    if sum(p.numel() for p in model.parameters()) != expected["student" if alias == "transfer" else "teacher"]:
        raise ValueError("Generation checkpoint has unexpected parameter count")
    with olmo_layer_rope(model):
        for offset in range(len(rows), len(tasks), BATCH):
            batch = tasks[offset:offset+BATCH]
            rendered = [tokenizer.apply_chat_template([{"role": "user", "content": prompt(args.domain, row)}],
                        tokenize=False, add_generation_prompt=True) for row in batch]
            data = tokenizer(rendered, padding=True, add_special_tokens=False, return_tensors="pt").to(args.device)
            output = model.generate(**data, max_new_tokens=MAX_NEW, num_beams=1, do_sample=False,
                                    use_cache=True, pad_token_id=tokenizer.pad_token_id)
            for task, generated, attention in zip(batch, output[:, data.input_ids.shape[1]:], data.attention_mask, strict=True):
                ids = generated.tolist()
                while ids and ids[-1] == tokenizer.pad_token_id:
                    ids.pop()
                rows.append({"id": task["id"], "completion": tokenizer.decode(ids, skip_special_tokens=False),
                             "generated_tokens": len(ids), "prompt_tokens": int(attention.sum())})
            save(path, rows, lines=True)
            print(args.domain, alias, len(rows), "/", len(tasks), flush=True)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return rows


def grade(args, tasks, rows):
    if args.domain == "math":
        return [score_math(task, row["completion"]) for task, row in zip(tasks, rows, strict=True)]
    with tempfile.TemporaryDirectory(prefix="qk-human-eval-empty-root-") as directory:
        root = Path(directory)
        work = [(code_prediction(row["completion"]), task, root) for task, row in zip(tasks, rows, strict=True)]
        with ThreadPoolExecutor(max_workers=6) as pool:
            return list(pool.map(lambda case: check_candidate(*case), work))


def report(args, tasks, original, compressed):
    a = grade(args, tasks, original)
    b = grade(args, tasks, compressed)
    gold, transfer = np.array(a) == "pass", np.array(b) == "pass"
    diff = transfer.astype(int) - gold.astype(int)
    band = interval(paired_accuracy(transfer, gold, 10_000, np.random.default_rng(20261218)))
    dump(args.output / "summary.json", {
        "dataset": DATASETS[args.domain], "questions": len(tasks), "teacher_pass": int(gold.sum()),
        "transfer_pass": int(transfer.sum()), "difference_pp": float(100 * np.mean(diff)),
        "paired_95ci_pp": [float(x) for x in band], "improved": int((diff == 1).sum()),
        "regressed": int((diff == -1).sum()),
        "teacher_generated_tokens": sum(row["generated_tokens"] for row in original),
        "transfer_generated_tokens": sum(row["generated_tokens"] for row in compressed),
        "teacher_hard_token_cap": sum(row["generated_tokens"] == MAX_NEW for row in original),
        "transfer_hard_token_cap": sum(row["generated_tokens"] == MAX_NEW for row in compressed),
        "outcomes": [{"id": task["id"], "teacher": x, "transfer": y,
                      "identical_completion": oa["completion"] == ob["completion"]}
                     for task, x, y, oa, ob in zip(tasks, a, b, original, compressed, strict=True)],
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--domain", choices=tuple(REPOS), required=True)
    parser.add_argument("--teacher", type=Path, required=True)
    parser.add_argument("--student", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--freeze-only", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    tasks, source = corpus(args.domain, args.data)
    freeze(args, tasks, source)
    if not args.freeze_only:
        original = generate(args, tasks, args.teacher, "teacher")
        compressed = generate(args, tasks, args.student, "transfer")
        report(args, tasks, original, compressed)


if __name__ == "__main__":
    main()
