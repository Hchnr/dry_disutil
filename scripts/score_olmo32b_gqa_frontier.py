"""Score pre-registered OLMo 3 32B GQA extensions against the fixed original teacher."""

import argparse
import fcntl
import gc
import json
import math
from pathlib import Path

import numpy as np
import torch
from long_book_nll import collect
from olmo32b_gqa_frontier import MIN_ACTIVE_PLANES, MOMENT_FRACTION, PRODUCT_CUTOFF, RMS_WEIGHT
from score_sharded_olmo_qk import (
    PROTOCOL,
    SEED,
    TASKS,
    completed,
    generate,
    load_sharded,
    verify_payload,
)
from score_sharded_olmo_qk_holdout import ORIGINAL_32B, frozen_plan, prepare
from tokenizers import Tokenizer

from drydistill import olmo_rope
from drydistill.eval_data import read_jsonl, sha256
from drydistill.eval_report import interval, paired_ppl
from drydistill.eval_run import save, task_inputs
from drydistill.eval_score import score_task

PROJECT = Path(__file__).resolve().parents[1]
MODES = ("product", "moment3")


def receipt(folder, names):
    return {name: sha256(folder / name) for name in names}


def plan(args):
    holdout, original = frozen_plan(args.source, args.development)
    if json.loads((args.holdout / "freeze.json").read_text()) != holdout:
        raise ValueError("Expected the completed original OLMo 3 32B holdout protocol")
    old_teacher = args.development / "teacher"
    holdout_teacher = args.holdout / "teacher"
    reference = {}
    for stage, folder, cohorts in (
        ("development", old_teacher, TASKS),
        ("holdout", holdout_teacher, holdout["cohorts"]),
    ):
        reference[stage] = {}
        for label in cohorts:
            path = folder / f"{label}.jsonl"
            if not completed(path):
                raise ValueError(f"Missing fixed original teacher data: {path}")
            reference[stage][label] = sha256(path)
    return {
        "original_development_freeze_sha256": sha256(ORIGINAL_32B),
        "original_holdout_freeze_sha256": sha256(args.holdout / "freeze.json"),
        "source_parameters": json.loads((old_teacher / "parameters.json").read_text())["parameters"],
        "source_weights": original["weights"],
        "source_files": original["source_files"],
        "devices": original["devices"],
        "split_at": original["split_at"],
        "development": original["protocol"],
        "holdout": holdout["cohorts"],
        "teacher_row_hashes": reference,
        "teacher_greedy_sha256": sha256(old_teacher / "generation.json"),
        "modes": {
            "product": {"threshold": PRODUCT_CUTOFF, "queries_per_key": 5, "rank": 16, "diagonal_rms": False},
            "moment3": {
                "target_parameter_fraction": MOMENT_FRACTION,
                "baseline": "product",
                "residual_moment_mix": 0.5,
                "self_mass": 0.25,
                "active_planes_per_query": MIN_ACTIVE_PLANES,
                "qk_rms_score_weight": RMS_WEIGHT,
                "diagonal_rms": True,
                "rms_rows_by_low_gain_isotropic_energy": [[0.02, 32], [0.002, 16], [0, 8]],
                "vo_relative_output_energy_clamp": [0.25, 4],
                "moment_prior": "Independent residual inputs and phase-averaged rotary plane energy",
            },
        },
        "code_sha256": receipt(
            PROJECT,
            (
                "scripts/score_olmo32b_gqa_frontier.py",
                "scripts/olmo32b_gqa_frontier.py",
                "scripts/olmo32b_gqa_moments.py",
                "src/drydistill/weight_moments.py",
            ),
        ),
        "decision": (
            "Both fixed designs enter original development. Only the smallest student among modes with upper "
            "95% paired PPL ratio at most 1.02 on both development sets advances. "
            "The same limit applies to all three frozen holdout cohorts."
        ),
        "upper_ratio": 1.02,
        "bootstrap_replicates": 10000,
        "bootstrap_seed": SEED,
        "calibration_tokens": 0,
        "training_steps": 0,
    }


def compare(teacher, student):
    teacher, student = [list(read_jsonl(path)) for path in (teacher, student)]
    if [(x["id"], x["tokens"]) for x in teacher] != [(x["id"], x["tokens"]) for x in student]:
        raise ValueError("Paired cohort does not match the frozen teacher rows")
    count = sum(x["tokens"] for x in teacher)
    ppl = [math.exp(sum(x["nll"] for x in rows) / count) for rows in (teacher, student)]
    ci = interval(paired_ppl(student, teacher, 10_000, np.random.default_rng(SEED)))
    return {
        "documents": len(teacher),
        "tokens": count,
        "teacher_ppl": ppl[0],
        "student_ppl": ppl[1],
        "ppl_ratio": ppl[1] / ppl[0],
        "paired_ratio_95ci": [float(x) for x in ci],
    }


def scores(args, protocol, mode, stage, prepared):
    parent = args.development if stage == "development" else args.holdout
    prior = parent / "teacher"
    output = args.output / mode / stage
    output.mkdir(parents=True, exist_ok=True)
    overlay = args.output / mode / "overlay"
    descriptor = json.loads((overlay / "overlay.json").read_text())
    expected = protocol["source_parameters"] - descriptor["saved_parameters"]
    result = {
        "parameters": expected,
        "removed_parameters": descriptor["saved_parameters"],
        "overlay_sha256": sha256(overlay / "overlay.json"),
        "freeze_sha256": sha256(args.output / "freeze.json"),
    }
    todo = [name for name in prepared if not completed(output / f"{name}.jsonl")]
    generations = output / "generation.json"
    if todo or (stage == "development" and not generations.exists()):
        model = load_sharded(args.source, protocol["devices"], protocol["split_at"], overlay)
        if sum(p.numel() for p in model.parameters()) != expected:
            raise ValueError("Physical parameter count differs from source and overlay")
        with olmo_rope.olmo_layer_rope(model):
            for label in todo:
                batches, spec = prepared[label]
                context = spec.get("long", False)
                chunk = spec["logits_chunk"]
                dev = model.get_input_embeddings().weight.device
                rows = (
                    collect(model, batches, chunk, dev)
                    if context
                    else score_task(model, batches, chunk, fused=True)
                )
                path = output / f"{label}.jsonl"
                save(path, rows, lines=True)
                save(path.with_suffix(".sha256"), {"sha256": sha256(path)})
                row = compare(prior / path.name, path)
                print(mode, stage, label, row, flush=True)
            if stage == "development" and not generations.exists():
                save(generations, generate(model, Tokenizer.from_file(str(args.source / "tokenizer.json"))))
        del model
        gc.collect()
        torch.cuda.empty_cache()
    result["cohorts"] = {}
    for label in prepared:
        name = f"{label}.jsonl"
        row = compare(prior / name, output / name)
        row["pass_at_2pct"] = row["paired_ratio_95ci"][1] <= protocol["upper_ratio"]
        result["cohorts"][label] = row
    if stage == "development":
        original = json.loads((prior / generations.name).read_text())
        current = json.loads(generations.read_text())
        result["greedy"] = []
        for expected_row, observed in zip(original, current, strict=True):
            if (expected_row["id"], expected_row["prefix_token_ids"]) != (
                observed["id"],
                observed["prefix_token_ids"],
            ):
                raise ValueError("Greedy prompts changed relative to the original teacher")
            exact = expected_row["generated_token_ids"] == observed["generated_token_ids"]
            result["greedy"].append({"id": observed["id"], "exact": exact})
    result["all_cohorts_pass"] = all(row["pass_at_2pct"] for row in result["cohorts"].values())
    save(output / "summary.json", result)
    return result


@torch.inference_mode()
def run(args, frozen):
    verify_payload(args.source, frozen["source_weights"])
    tokenizer = Tokenizer.from_file(str(args.source / "tokenizer.json"))
    dev_inputs = {
        task: (task_inputs(folder, task, tokenizer, PROTOCOL, PROTOCOL, None), PROTOCOL)
        for task, folder in TASKS.items()
    }
    outcomes = {mode: scores(args, frozen, mode, "development", dev_inputs) for mode in MODES}
    passed = [mode for mode in MODES if outcomes[mode]["all_cohorts_pass"]]
    admitted = min(passed, key=lambda mode: outcomes[mode]["parameters"]) if passed else None
    save(args.output / "admission.json", {"admitted": admitted, "development": outcomes})
    if admitted:
        holdout = {label: (prepare(spec, tokenizer), spec) for label, spec in frozen["holdout"].items()}
        final = scores(args, frozen, admitted, "holdout", holdout)
    else:
        final = None
    save(args.output / "summary.json", {"admitted": admitted, "development": outcomes, "holdout": final})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--development", type=Path, required=True)
    parser.add_argument("--holdout", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--freeze-only", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / "freeze.json"
    with (args.output / "evaluation.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        frozen = plan(args)
        if path.exists() and json.loads(path.read_text()) != frozen:
            raise ValueError("Supplementary study protocol or source changed after freezing")
        if not path.exists():
            save(path, frozen)
        if not args.freeze_only:
            run(args, frozen)
