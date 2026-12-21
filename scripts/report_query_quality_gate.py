"""Audit the frozen OLMo 3 language-modeling and downstream quality criteria."""

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

from drydistill.eval_report import interval, paired_accuracy, paired_ppl, read_run


def checked_runs(lock, results, model, task):
    meta, records = read_run(results / task / model)
    expected = lock["datasets"][task]
    if (meta["alias"] != model or meta["checkpoint"] != lock["model_paths"][model]
            or meta["tokenizer_sha256"] != lock["frozen_files"][model]["tokenizer.json"]["sha256"]
            or meta["source_hashes"]["config.json"] != lock["frozen_files"][model]["config.json"]["sha256"]
            or meta["protocol"]["scorer"] != lock["scorer"]["src/drydistill/eval_score.py"]
            or meta["protocol"]["olmo_layer_rope"] != lock["scorer"]["src/drydistill/olmo_rope.py"]
            or meta["data"][task]["sha256"] != expected["file"]["sha256"]
            or len(records[task]) != expected["documents"]):
        raise ValueError(f"Changed model, data or scoring protocol for {task}/{model}")
    for filename, digest in meta["source_hashes"].items():
        if digest != lock["frozen_files"][model][filename]["sha256"]:
            raise ValueError(f"Changed checkpoint metadata {task}/{model}/{filename}")
    for key in ("context_length", "tokens_per_batch", "logits_chunk"):
        if meta["protocol"][key] != lock["settings"][key]:
            raise ValueError(f"Changed {key} on {task}/{model}")
    return meta, records[task]


def decision(lo, hi, threshold, smaller=False):
    if smaller:
        return "pass" if hi <= threshold else "fail" if lo > threshold else "uncertain"
    return "pass" if lo >= threshold else "fail" if hi < threshold else "uncertain"


def row_result(model, task, base, observed, value, draws, criterion=None, smaller=False):
    lo, hi = interval(draws)
    return {"model": model, "task": task, "teacher_value": base, "student_value": observed,
            "difference": value, "ci95_lower": lo, "ci95_upper": hi, "threshold": criterion,
            "decision": decision(lo, hi, criterion, smaller) if criterion is not None else "secondary",
            "items": None, "changed_prediction_pct": None, "correct_to_wrong": None, "wrong_to_correct": None}


def run(args):
    lock = json.loads(args.protocol.read_text())
    gate = lock["gate"]
    reps, seed = (lock["settings"][key] for key in ("paired_bootstrap", "seed"))
    tasks = lock["datasets"]
    base = {task: checked_runs(lock, args.results, "teacher", task) for task in tasks}
    paired = {}
    for task, (_, scores) in base.items():
        for row in scores:
            item = {"task": task, "id": row["id"], "target_tokens": None,
                    "teacher_nll": None, "teacher_prediction": None, "label": None}
            if task == "wiki_test":
                item.update(target_tokens=row["tokens"], teacher_nll=row["nll"])
            else:
                item.update(teacher_prediction=row["pred"], label=row["label"])
            paired[(task, row["id"])] = item
    entries, results = [], {}
    for model in lock["model_paths"]:
        if model == "teacher":
            continue
        rng = np.random.default_rng(seed)
        accuracy = {}
        result = []
        counts = set()
        for task, (protocol, teacher) in base.items():
            conf, candidate = checked_runs(lock, args.results, model, task)
            if (protocol["protocol"] != conf["protocol"] or protocol["data"] != conf["data"]
                    or [r["id"] for r in teacher] != [r["id"] for r in candidate]):
                raise ValueError(f"Unpaired scoring on {task}/{model}")
            for row in candidate:
                item = paired[(task, row["id"])]
                item[f"{model}_nll"] = row.get("nll")
                item[f"{model}_prediction"] = row.get("pred")
            counts.add((protocol["parameters"], conf["parameters"]))
            if task == "wiki_test":
                tokens = sum(r["tokens"] for r in teacher)
                a = math.exp(sum(r["nll"] for r in teacher) / tokens)
                b = math.exp(sum(r["nll"] for r in candidate) / tokens)
                changes = 100 * (paired_ppl(candidate, teacher, reps, rng) - 1)
                result.append(row_result(model, task, a, b, 100*(b/a-1), changes,
                                         gate["wiki_test_ppl_upper_relative_percent"], smaller=True))
            else:
                a, b = ([r["correct"] for r in rows] for rows in (teacher, candidate))
                if any(x["label"] != y["label"] for x, y in zip(teacher, candidate, strict=True)):
                    raise ValueError(f"Changed gold labels on {task}")
                a_rate, b_rate = 100*np.mean(a), 100*np.mean(b)
                changes = paired_accuracy(b, a, reps, rng)
                if task in gate["macro_tasks"]:
                    accuracy[task] = (a_rate, b_rate, changes)
                    cutoff = gate["each_core_task_lower_pp"]
                else:
                    cutoff = None
                result.append(row_result(model, task, a_rate, b_rate, b_rate-a_rate, changes, cutoff))
                changed = sum(x["pred"] != y["pred"] for x, y in zip(teacher, candidate, strict=True))
                result[-1].update(items=len(a), changed_prediction_pct=100*changed/len(a),
                                  correct_to_wrong=sum(x > y for x, y in zip(a, b, strict=True)),
                                  wrong_to_correct=sum(x < y for x, y in zip(a, b, strict=True)))
        a, b, distributions = zip(*(accuracy[task] for task in gate["macro_tasks"]), strict=True)
        a_mean, b_mean = np.mean(a), np.mean(b)
        result.append(row_result(model, "accuracy_macro", a_mean, b_mean, b_mean-a_mean,
                                 np.stack(distributions).mean(0), gate["macro_accuracy_lower_pp"]))
        if len(counts) != 1:
            raise ValueError(f"Changed parameter counts for {model}")
        teacher_count, count = counts.pop()
        criteria = [entry["decision"] for entry in result if entry["threshold"] is not None]
        passed = "fail" if count >= teacher_count or "fail" in criteria else "uncertain" if "uncertain" in criteria else "pass"
        results[model] = {"parameters": count, "teacher_parameters": teacher_count, "qualification": passed}
        entries.extend(result)
        print(model, results[model], flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "quality_gate.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=entries[0].keys())
        writer.writeheader()
        writer.writerows(entries)
    with (args.output / "quality_gate_per_item.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=next(iter(paired.values())).keys())
        writer.writeheader()
        writer.writerows(paired.values())
    (args.output / "quality_gate_decisions.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results/query_quality_gate"))
    parser.add_argument("--protocol", type=Path, default=Path("reports/query_compact/quality_gate_protocol.json"))
    parser.add_argument("--output", type=Path, default=Path("reports/query_compact"))
    run(parser.parse_args())
