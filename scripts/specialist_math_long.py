"""A disjoint paired GSM8K probe with a fixed 4096-token free-generation cap."""

import argparse
import gc
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer

from compression_nll import load_checkpoint
from specialist_transfer_generation import SAMPLE_SALT, corpus, extract_answer, fingerprint, prompt, score_math
from drydistill.eval_data import sha256
from drydistill.eval_report import interval, paired_accuracy
from drydistill.olmo_rope import olmo_layer_rope
from drydistill.single_probe import dump

BEGIN = 80
COUNT = 4
CAP = 4096


def freeze(args):
    _, source = corpus("math", args.data)
    lines = (args.data / source["file"]).read_text().splitlines()
    tasks = [{"id": f"gsm8k-test-{i:04d}", **json.loads(line)} for i, line in enumerate(lines)]
    tasks.sort(key=lambda row: hashlib.sha256(f"{SAMPLE_SALT}:{row['id']}".encode()).digest())
    tasks = tasks[BEGIN:BEGIN+COUNT]
    spec = json.loads((args.student / "mapping.json").read_text())
    teacher, transfer = fingerprint(args.teacher), fingerprint(args.student)
    if teacher["source.json"] != spec["source_manifest_sha256"] or teacher["tokenizer.json"] != transfer["tokenizer.json"]:
        raise ValueError("Mismatched teacher and transfer")
    evidence = {
        "dataset": "GSM8K test", "source": source, "selection": "ranks 81 to 84 of prior fixed hash order",
        "tasks": [{"id": row["id"], "prompt_sha256": hashlib.sha256(prompt("math", row).encode()).hexdigest()}
                  for row in tasks],
        "max_new_tokens": CAP, "batch": COUNT, "decoding": "BF16 greedy with cache and corrected per-layer RoPE",
        "math_metrics": ["strict complete answer tag with correct number", "existing final boxed-number fallback"],
        "teacher": teacher, "transfer": transfer,
        "params": {"teacher": spec["original_parameters"], "transfer": spec["parameters"]},
        "code_sha256": {name: sha256(name) for name in ("scripts/specialist_math_long.py",
                        "scripts/specialist_transfer_generation.py", "src/drydistill/olmo_rope.py", "scripts/compression_nll.py")},
    }
    out = args.output / "freeze.json"
    if out.exists() and json.loads(out.read_text()) != evidence:
        raise ValueError("Changed long-budget GSM8K protocol")
    if not out.exists():
        dump(out, evidence)
    return tasks, evidence


@torch.inference_mode()
def generate(args, tasks, alias, path, count):
    output = args.output / f"{alias}.json"
    if output.exists():
        rows = json.loads(output.read_text())
        if [row["id"] for row in rows] == [task["id"] for task in tasks]:
            return rows
        raise ValueError("Unexpected task IDs in generated outputs")
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, padding_side="left")
    model = load_checkpoint(path, args.device)
    if sum(p.numel() for p in model.parameters()) != count:
        raise ValueError("Wrong parameter count for the math diagnostic")
    rendered = [
        tokenizer.apply_chat_template([{"role": "user", "content": prompt("math", task)}],
                                      tokenize=False, add_generation_prompt=True)
        for task in tasks
    ]
    data = tokenizer(rendered, padding=True, add_special_tokens=False, return_tensors="pt").to(args.device)
    with olmo_layer_rope(model):
        tokens = model.generate(**data, max_new_tokens=CAP, num_beams=1, do_sample=False,
                                use_cache=True, pad_token_id=tokenizer.pad_token_id)
    rows = []
    for task, seq in zip(tasks, tokens[:, data.input_ids.shape[1]:], strict=True):
        ids = seq.tolist()
        while ids and ids[-1] == tokenizer.pad_token_id:
            ids.pop()
        text = tokenizer.decode(ids, skip_special_tokens=False)
        rows.append({"id": task["id"], "completion": text, "tokens": len(ids), "hit_cap": len(ids) == CAP,
                     "tagged": extract_answer(text)[1], "grade": score_math(task, text)})
    dump(output, rows)
    print(alias, len(rows), "generated", flush=True)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return rows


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
    tasks, evidence = freeze(args)
    if args.freeze_only:
        return
    before = generate(args, tasks, "teacher", args.teacher, evidence["params"]["teacher"])
    after = generate(args, tasks, "transfer", args.student, evidence["params"]["transfer"])
    stats = {}
    for name, strict in (("required_final_tag", True), ("allow_boxed_fallback", False)):
        a,b = [np.array([r["grade"] == "pass" and (r["tagged"] or not strict) for r in rows])
               for rows in (before, after)]
        ci = interval(paired_accuracy(b, a, 10_000, np.random.default_rng(20261218)))
        stats[name] = {"teacher_pass": int(a.sum()), "transfer_pass": int(b.sum()),
                       "difference_pp": 100 * float(b.mean() - a.mean()), "paired_95ci_pp": [float(x) for x in ci]}
    model_rows = {name: [{k:v for k,v in row.items() if k != "completion"} for row in rows]
                  for name,rows in (("teacher", before), ("transfer", after))}
    dump(args.output / "summary.json", {"questions": len(tasks), "max_new_tokens": CAP, "metrics": stats,
                                        "details": model_rows})


if __name__ == "__main__":
    main()
