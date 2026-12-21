"""Score the physically aligned OLMo 2 checkpoint on the original full general gate."""

import argparse
import csv
import hashlib
import json
import math
import shutil
from pathlib import Path

import numpy as np
import torch
from olmo2_plane_validation import load_checkpoint
from report_query_quality_gate import checked_runs, row_result
from report_query_quality_gate import run as report_quality
from score_olmo32b_quality import write_json
from tokenizers import Tokenizer

from drydistill.eval_data import sha256
from drydistill.eval_report import paired_accuracy, paired_ppl
from drydistill.eval_run import save, task_inputs
from drydistill.eval_score import score_task

OLD_REPORT = Path("reports/query_compact/olmo2_diagonal_general_quality")
OLD_RESULTS = Path("results/olmo2_diagonal_general_quality")
PHYSICAL = Path("reports/query_compact/olmo2_physical_qk_alignment")
CANDIDATE = Path("/tmp/dry_disutil_20261218/olmo2_7b/physical-qk-aligned")
REPORT = Path("reports/query_compact/olmo2_physical_qk_alignment_general")
RESULTS = Path("results/olmo2_physical_qk_alignment_general")
DATA = Path("data/eval")
OLD = "ffn_diagonal_propagation_4pct"
NEW = CANDIDATE.name
COUNTS = {"wiki_test": 60, "piqa": 1838, "arc_easy": 2376, "hellaswag": 10042}


def read(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def cache_fingerprints(folder, task):
    return {name: sha256(folder / name) for name in ("collected.json", f"{task}.jsonl")}


def freeze(args):
    reference = OLD_REPORT / "protocol.json"
    qualified = OLD_REPORT / "quality_gate_decisions.json"
    original = read(reference)
    export, old_plan, holdout = (PHYSICAL / name for name in ("export.json", "plan.json", "quality.json"))
    physical = read(export)
    old_choice = read(qualified)[OLD]
    if (read(CANDIDATE / "mapping.json") != physical or physical["plan_sha256"] != sha256(old_plan)
            or not read(holdout)["passes_old_teacher_gate"] or physical["parameters"] != 7_006_195_712
            or physical["base"] != original["model_paths"][OLD]
            or physical["base_model_sha256"] != original["frozen_files"][OLD]["model.safetensors"]["sha256"]
            or old_choice["qualification"] != "pass" or old_choice["parameters"] != original["parameters"][OLD]
            or {name: spec["documents"] for name, spec in original["datasets"].items()} != COUNTS
            or original["gate"]["macro_tasks"] != list(COUNTS)[1:]):
        raise ValueError("Expected the PPL-qualified physical 16-row checkpoint and the unchanged full general cohort")
    files = {name: {"sha256": sha256(CANDIDATE / name)} for name in ("config.json", "tokenizer.json", "mapping.json")}
    files["model.safetensors"] = {"sha256": physical["model_sha256"]}
    if files["tokenizer.json"] != original["frozen_files"]["teacher"]["tokenizer.json"]:
        raise ValueError("The new physical model changed the original tokenizer")
    footprints = {}
    for task in COUNTS:
        if sha256(DATA / f"{task}.jsonl") != original["datasets"][task]["file"]["sha256"]:
            raise ValueError(f"Changed original evaluator input {task}")
        footprints[task] = {}
        for role in ("teacher", OLD):
            metadata, scores = checked_runs(original, OLD_RESULTS, role, task)
            if metadata["parameters"] != original["parameters"][role] or len(scores) != COUNTS[task]:
                raise ValueError(f"Unexpected prior cache counts for {task}/{role}")
            footprints[task][role] = cache_fingerprints(OLD_RESULTS / task / role, task)
    plan = {**original, "model_paths": {"teacher": original["model_paths"]["teacher"], NEW: str(CANDIDATE)},
            "parameters": {"teacher": physical["original_parameters"], NEW: physical["parameters"]},
            "frozen_files": {"teacher": original["frozen_files"]["teacher"], NEW: files},
            "scorer": {**original["scorer"], f"scripts/{Path(__file__).name}": sha256(__file__)},
            "reference_receipts": {str(path): sha256(path) for path in (reference, qualified, export, old_plan, holdout)},
            "old_student": OLD, "cached_source": str(OLD_RESULTS), "reference_cache_hashes": footprints,
            "selection_questions": sum(COUNTS[task] for task in list(COUNTS)[1:]), "device": args.device,
            "delta_comparison": "Compare new and old students on paired archived IDs and labels using the same 10,000-draw bootstrap. No secondary student-to-student gate."}
    args.report.mkdir(parents=True, exist_ok=False)
    write_json(args.report / "protocol.json", plan)


def old_comparison(lock, args, path):
    old = read(OLD_REPORT / "protocol.json")
    rng = np.random.default_rng(lock["settings"]["seed"])
    reps = lock["settings"]["paired_bootstrap"]
    entries, accuracy = [], {}
    for task in COUNTS:
        _, before = checked_runs(old, OLD_RESULTS, OLD, task)
        _, after = checked_runs(lock, args.results, NEW, task)
        if any((a["id"], a.get("label")) != (b["id"], b.get("label"))
               for a, b in zip(before, after, strict=True)):
            raise ValueError(f"The old and new students have unpaired item identifiers or labels in {task}")
        if task == "wiki_test":
            totals = [math.exp(sum(r["nll"] for r in rows) / sum(r["tokens"] for r in rows)) for rows in (before, after)]
            difference = 100 * (totals[1] / totals[0] - 1)
            draws = 100 * (paired_ppl(after, before, reps, rng) - 1)
        else:
            aa, bb = ([r["correct"] for r in records] for records in (before, after))
            totals = [100 * np.mean(value) for value in (aa, bb)]
            difference = totals[1] - totals[0]
            draws = paired_accuracy(bb, aa, reps, rng)
            accuracy[task] = (*totals, draws)
        row = row_result(NEW, task, *totals, difference, draws)
        row["items"] = len(before)
        if task != "wiki_test":
            row["changed_prediction_pct"] = 100 * sum(a["pred"] != b["pred"] for a, b in zip(before, after, strict=True)) / len(before)
            row["correct_to_wrong"] = sum(a > b for a, b in zip(aa, bb, strict=True))
            row["wrong_to_correct"] = sum(a < b for a, b in zip(aa, bb, strict=True))
        entries.append(row)
    first, second, draws = zip(*(accuracy[name] for name in lock["gate"]["macro_tasks"]), strict=True)
    a, b = np.mean(first), np.mean(second)
    entries.append(row_result(NEW, "accuracy_macro", a, b, b - a, np.mean(draws, axis=0)))
    for row in entries:
        row["reference_value"] = row.pop("teacher_value")
        row["reference"] = OLD
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=entries[0].keys())
        writer.writeheader()
        writer.writerows(entries)


@torch.inference_mode()
def evaluate(args):
    path = args.report / "protocol.json"
    lock = read(path)
    if args.device != lock["device"]:
        raise ValueError("Run the new student on the registered CUDA device")
    for name, expected in {**lock["scorer"], **lock["reference_receipts"]}.items():
        if expected != "native-olmo2" and sha256(name) != expected:
            raise ValueError(f"A frozen scorer or quality receipt changed: {name}")
    for task, sources in lock["reference_cache_hashes"].items():
        for role, hashes in sources.items():
            original = Path(lock["cached_source"]) / task / role
            if cache_fingerprints(original, task) != hashes:
                raise ValueError(f"Changed previously accepted cache {task}/{role}")
            if role == "teacher":
                fresh = args.results / task / role
                if not fresh.exists():
                    shutil.copytree(original, fresh)
                if cache_fingerprints(fresh, task) != hashes:
                    raise ValueError(f"Fresh destination cache differs for {task}/{role}")
    weights = {name: digest(CANDIDATE / name) for name in lock["frozen_files"][NEW]}
    if any(weights[k] != spec["sha256"] for k, spec in lock["frozen_files"][NEW].items()):
        raise ValueError("Changed aligned BF16 model inputs")
    tokenizer = Tokenizer.from_file(str(CANDIDATE / "tokenizer.json"))
    net = load_checkpoint(CANDIDATE, args.device)
    count = sum(parameter.numel() for parameter in net.parameters())
    if count != lock["parameters"][NEW]:
        raise ValueError("Unexpected physical parameter count for the aligned student")
    print(NEW, "loaded", count, flush=True)
    settings = lock["settings"]
    scorer = {**settings, "precision": "bfloat16", "fused_cross_entropy": True,
              "olmo_layer_rope": "native-olmo2", "scorer": lock["scorer"]["src/drydistill/eval_score.py"]}
    for task, data in lock["datasets"].items():
        if sha256(DATA / f"{task}.jsonl") != data["file"]["sha256"]:
            raise ValueError(f"Changed input text for {task}")
        folder = args.results / task / NEW
        marker = folder / "collected.json"
        if marker.exists():
            checked_runs(lock, args.results, NEW, task)
            continue
        inputs = task_inputs(DATA, task, tokenizer, settings, settings, None)
        rows = score_task(net, inputs, settings["logits_chunk"], True)
        if len(rows) != data["documents"]:
            raise ValueError(f"Incomplete score for {task}")
        folder.mkdir(parents=True, exist_ok=True)
        dest = folder / f"{task}.jsonl"
        save(dest, rows, lines=True)
        save(marker, {"alias": NEW, "checkpoint": str(CANDIDATE), "parameters": count, "source_hashes": weights,
                      "tokenizer_sha256": weights["tokenizer.json"], "limit": None, "protocol": scorer,
                      "data": {task: {"sha256": data["file"]["sha256"], "items": data["documents"]}},
                      "tasks": {task: {"items": len(rows), "sha256": sha256(dest)}}})
        print(NEW, task, len(rows), flush=True)
    report_quality(argparse.Namespace(protocol=path, output=args.report, results=args.results))
    old_comparison(lock, args, args.report / "paired_vs_original_4p033.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "evaluate"))
    parser.add_argument("--report", type=Path, default=REPORT)
    parser.add_argument("--results", type=Path, default=RESULTS)
    parser.add_argument("--device", default="cuda:6", choices=("cuda:6",))
    args = parser.parse_args()
    {"freeze": freeze, "evaluate": evaluate}[args.action](args)
