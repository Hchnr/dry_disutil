"""Reuse the frozen 32B general-quality protocol for the exact-width diagonal student."""

import argparse
import gc
import json
import math
import shutil
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from score_olmo32b_quality import EXPERIMENT, REPORT, evaluate, write_json
from score_sharded_olmo_qk import load_sharded
from tokenizers import Tokenizer

from drydistill.eval_data import sha256
from drydistill.eval_report import interval, paired_accuracy, paired_ppl, read_run
from drydistill.eval_run import save, task_inputs
from drydistill.eval_score import score_task
from drydistill.olmo_rope import olmo_layer_rope

BASELINE_RESULTS = Path("results/olmo32b_general_quality")
FULL_RESULTS = Path("results/olmo32b_matched3_general_quality")
FULL_REPORT = Path("reports/query_compact/32b_matched3_general_quality")
FULL_ALIAS = "ffn_matched3"
ALIAS = "diagonal_local"


def cache_receipt(folder, task):
    meta, rows = read_run(folder)
    return {
        "collected_sha256": sha256(folder / "collected.json"),
        "rows_sha256": meta["tasks"][task]["sha256"],
        "items": len(rows[task]),
    }


def freeze(args):
    old = REPORT / "protocol.json"
    original = json.loads(old.read_text())
    full_path = FULL_REPORT / "protocol.json"
    full = json.loads(full_path.read_text())
    for key in ("source", "split_at", "settings", "datasets", "gate"):
        if original[key] != full[key]:
            raise ValueError(f"The old full-covariance comparison differs in {key}")
    root = EXPERIMENT / "ffn_diagonal" / ALIAS
    overlay = root / "overlay"
    result = root / "summary.json"
    qualification = json.loads(result.read_text())
    design = root.parent / "freeze.json"
    published = Path("reports/query_compact/32b_ffn_diagonal_freeze.json")
    candidate = json.loads(design.read_text())["modes"][ALIAS]
    desc = json.loads((overlay / "overlay.json").read_text())
    digest = sha256(overlay / "overlay.json")
    if (
        not qualification["holdout"]["all_cohorts_pass"]
        or digest != qualification["overlay_sha256"]
        or sha256(design) != sha256(published)
        or desc["mask_sha256"] != candidate["mask_sha256"]
        or desc["ffn_widths"] != candidate["widths"]
        or qualification["parameters"] != full["parameters"][FULL_ALIAS]
    ):
        raise ValueError("The same-width diagonal candidate must be the exact approved 32B physical student")
    teacher_files = original["frozen_files"]["teacher"]
    original["overlay_path"] = str(overlay)
    original["model_paths"] = {"teacher": original["source"], ALIAS: str(overlay)}
    original["parameters"] = {
        "teacher": original["parameters"]["teacher"],
        ALIAS: qualification["parameters"],
    }
    original["frozen_files"] = {
        "teacher": teacher_files,
        ALIAS: {**teacher_files, "overlay.json": {"sha256": digest}},
    }
    original["teacher_cache_from"] = {
        "protocol": str(old),
        "sha256": sha256(old),
        "devices": ["cuda:4", "cuda:2"],
    }
    original["candidate_devices"] = args.devices
    original["physical_holdout"] = {"path": str(result), "sha256": sha256(result)}
    original["physical_design"] = {"path": str(design), "sha256": sha256(design)}
    original["full_covariance_comparator"] = {"protocol": str(full_path), "sha256": sha256(full_path)}
    original["scorer"]["scripts/score_olmo32b_diagonal_quality.py"] = sha256(__file__)
    original["teacher_cache_hashes"], original["full_covariance_hashes"] = {}, {}
    args.report.mkdir(parents=True, exist_ok=False)
    shutil.copytree(BASELINE_RESULTS / "inputs", args.results / "inputs")
    for task, spec in original["datasets"].items():
        if sha256(args.results / "inputs" / f"{task}.jsonl") != spec["file"]["sha256"]:
            raise ValueError(f"Changed frozen general-task cohort {task}")
        teacher = BASELINE_RESULTS / task / "teacher"
        full_rows = FULL_RESULTS / task / FULL_ALIAS
        if cache_receipt(teacher, task) != cache_receipt(FULL_RESULTS / task / "teacher", task):
            raise ValueError(f"Teacher cache differs from the same-budget full comparison: {task}")
        original["teacher_cache_hashes"][task] = cache_receipt(teacher, task)
        original["full_covariance_hashes"][task] = cache_receipt(full_rows, task)
        shutil.copytree(teacher, args.results / task / "teacher")
    write_json(args.report / "protocol.json", original)


@torch.inference_mode()
def teacher_device_replay(args, frozen):
    original = args.results / "inputs"
    settings = frozen["settings"]
    tokenizer = Tokenizer.from_file(str(Path(frozen["source"]) / "tokenizer.json"))
    model = load_sharded(Path(frozen["source"]), args.devices, frozen["split_at"])
    observations = {}
    with olmo_layer_rope(model):
        for task in frozen["datasets"]:
            prepared = task_inputs(original, task, tokenizer, settings, settings, None)
            all_batches = {}
            for i, batch in enumerate(prepared):
                for row in batch.rows:
                    all_batches.setdefault(row.item, set()).add(i)
            ids = min((sorted(indices) for indices in all_batches.values()), key=lambda x: (len(x), x))
            batches = [prepared[i] for i in ids]
            total = Counter(row.item for batch in prepared for row in batch.rows)
            present = Counter(row.item for batch in batches for row in batch.rows)
            complete = {item for item in present if present[item] == total[item]}
            _, cached = read_run(args.results / task / "teacher")
            reference = {row["id"]: row for row in cached[task] if row["id"] in complete}
            actual = {
                row["id"]: row
                for row in score_task(model, batches, settings["logits_chunk"], True)
                if row["id"] in complete
            }
            if actual.keys() != reference.keys() or not actual:
                raise ValueError(f"Device replay failed to pair complete records for {task}")
            if task == "wiki_test":
                if any(actual[k]["tokens"] != reference[k]["tokens"] for k in actual):
                    raise ValueError("Device replay changed WikiText evaluation tokens")
                maximum = max(abs(actual[k]["nll"] - reference[k]["nll"]) for k in actual)
                changes = None
            else:
                maximum = max(
                    abs(v - r)
                    for k in actual
                    for v, r in zip(
                        actual[k]["log_likelihoods"], reference[k]["log_likelihoods"], strict=True
                    )
                )
                changes = sum(actual[k]["pred"] != reference[k]["pred"] for k in actual)
            observations[task] = {
                "unchanged_original_packed_batch_indices": ids,
                "complete_items": len(actual),
                "maximum_absolute_nll_difference": maximum,
                "changed_predictions": changes,
                "ids": sorted(actual),
            }
    del model
    gc.collect()
    torch.cuda.empty_cache()
    save(
        args.report / "teacher_device_replay.json",
        {
            "original_devices": frozen["teacher_cache_from"]["devices"],
            "replay_devices": args.devices,
            "selection": "The fewest original packed batches needed to cover a complete item; ties by earliest index.",
            "published_teacher_cache_never_replaced": True,
            "tasks": observations,
        },
    )


def paired_full_quality(args, lock):
    rng = np.random.default_rng(lock["settings"]["seed"])
    repeats = lock["settings"]["paired_bootstrap"]
    draws_by_task = []
    means = []
    result = {}
    for task in lock["datasets"]:
        _, old = read_run(FULL_RESULTS / task / FULL_ALIAS)
        _, new = read_run(args.results / task / ALIAS)
        a, b = old[task], new[task]
        if [(x["id"], x["tokens"]) for x in a] != [(x["id"], x["tokens"]) for x in b]:
            raise ValueError(f"The same-budget quality comparison has different prepared rows: {task}")
        if task == "wiki_test":
            count = sum(row["tokens"] for row in a)
            delta = 100 * (math.exp(sum(y["nll"] - x["nll"] for x, y in zip(a, b, strict=True)) / count) - 1)
            ci = interval(100 * (paired_ppl(b, a, repeats, rng) - 1))
            unit = "ppl_percent"
        else:
            aa, bb = ([row["correct"] for row in seq] for seq in (a, b))
            if [row["label"] for row in a] != [row["label"] for row in b]:
                raise ValueError(f"Changed held-out quality labels under same-budget comparison: {task}")
            delta = 100 * (np.mean(bb) - np.mean(aa))
            dist = paired_accuracy(bb, aa, repeats, rng)
            ci = interval(dist)
            draws_by_task.append(dist)
            means.append(delta)
            unit = "accuracy_pp"
        result[task] = {"delta": float(delta), "paired_95ci": [float(i) for i in ci], "unit": unit}
    result["accuracy_macro"] = {
        "delta": float(np.mean(means)),
        "paired_95ci": [float(i) for i in interval(np.stack(draws_by_task).mean(0))],
        "unit": "accuracy_pp",
    }
    save(args.report / "paired_vs_full_covariance.json", result)


def run(args):
    frozen = json.loads((args.report / "protocol.json").read_text())
    if args.devices != frozen["candidate_devices"]:
        raise ValueError("The new score must use the preregistered GPU pair")
    for key in ("teacher_cache_from", "physical_holdout", "physical_design", "full_covariance_comparator"):
        receipt = frozen[key]
        if sha256(receipt["protocol"] if "protocol" in receipt else receipt["path"]) != receipt["sha256"]:
            raise ValueError(f"Frozen quality reference changed: {key}")
    for name, digest in frozen["scorer"].items():
        if sha256(name) != digest:
            raise ValueError(f"Changed frozen general-quality implementation: {name}")
    for task in frozen["datasets"]:
        if (
            cache_receipt(args.results / task / "teacher", task) != frozen["teacher_cache_hashes"][task]
            or cache_receipt(FULL_RESULTS / task / FULL_ALIAS, task) != frozen["full_covariance_hashes"][task]
        ):
            raise ValueError(f"The copied 32B score cache changed for {task}")
    if not (args.report / "teacher_device_replay.json").exists():
        teacher_device_replay(args, frozen)
    evaluate(args)
    paired_full_quality(args, frozen)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "evaluate"))
    parser.add_argument(
        "--report", type=Path, default=Path("reports/query_compact/32b_diagonal_general_quality")
    )
    parser.add_argument("--results", type=Path, default=Path("results/olmo32b_diagonal_general_quality"))
    parser.add_argument("--devices", nargs=2, default=["cuda:0", "cuda:1"])
    args = parser.parse_args()
    (freeze if args.action == "freeze" else run)(args)
