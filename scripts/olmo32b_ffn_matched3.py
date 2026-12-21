"""Match the real 32B pure-Q/K budget by transporting a fixed FFN width allocation."""

import argparse
import fcntl
import json
from pathlib import Path

import torch
from safetensors.torch import save_file
from score_olmo32b_ffn import export, load_variable_sharded, score_cohorts
from score_olmo32b_gqa_frontier import compare
from score_olmo32b_gqa_frontier import plan as reference_plan
from score_sharded_olmo_qk import PROTOCOL, TASKS, completed, load_sharded, verify_payload
from score_sharded_olmo_qk_holdout import prepare
from tokenizers import Tokenizer

from drydistill import olmo_rope
from drydistill.eval_data import sha256
from drydistill.eval_run import save, task_inputs

PROJECT = Path(__file__).resolve().parents[1]
BLOCK = 16


def profiles_file(args):
    return args.output / "static.json"


def mask_file(args):
    return args.output / "mask.safetensors"


@torch.inference_mode()
def profile(args):
    from olmo32b_ffn_group_profiles import profiles

    from drydistill.width_search import optimal_widths

    teacher = json.loads(args.original_freeze.read_text())
    base = json.loads(args.base_result.read_text())["holdout"]
    pure = json.loads(args.pure_result.read_text())["development"]["moment3"]
    if not base["all_cohorts_pass"] or base["overlay_sha256"] != sha256(args.base_overlay):
        raise ValueError("Use the verified 1.703% Q/K anchor")
    for name, digest in teacher["source_files"].items():
        if sha256(args.source / name) != digest:
            raise ValueError(f"Changed original weight source file {name}")
    verify_payload(args.source, teacher["weights"])
    model = load_sharded(args.source, teacher["devices"], teacher["split_at"], args.base_overlay.parent)
    if sum(p.numel() for p in model.parameters()) != base["parameters"]:
        raise ValueError("Loaded anchor parameters differ from the 1.703% receipt")
    width = model.config.intermediate_size
    unit = 3 * model.config.hidden_size
    layers = model.config.num_hidden_layers
    target = base["parameters"] - pure["parameters"]
    blocks = round(target / (unit * BLOCK))
    max_blocks = (2 * blocks) // layers
    ranks, risk = profiles(model)
    prefix, costs = ranks["local_order"], risk["local_order"]
    options = [list(range(max_blocks + 1)) for _ in range(layers)]
    sampled = [row[: max_blocks * BLOCK + 1 : BLOCK].tolist() for row in costs]
    selected = [v * BLOCK for v in optimal_widths(options, sampled, blocks)]
    mask = torch.zeros((layers, width), dtype=torch.bool)
    records = []
    for i, (count, order) in enumerate(zip(selected, prefix, strict=True)):
        mask[i, order[:count]] = True
        records.append(
            {
                "layer": i + 1,
                "width": width - count,
                "removed": count,
                "transported_risk": float(costs[i][count]),
            }
        )
    if int(mask.sum()) != blocks * BLOCK or sum(selected) != blocks * BLOCK:
        raise ValueError("Physical FFN mask missed the nearest 16-row allocation")
    args.output.mkdir(parents=True, exist_ok=True)
    pending = mask_file(args).with_suffix(".partial")
    save_file({"remove": mask}, pending)
    pending.replace(mask_file(args))
    remaining = base["parameters"] - blocks * BLOCK * unit
    full = base["parameters"] + base["removed_parameters"]
    data = {
        "source_sha256": sha256(args.source / "source.json"),
        "original_32b_freeze_sha256": sha256(args.original_freeze),
        "base_overlay_sha256": sha256(args.base_overlay),
        "base_result_sha256": sha256(args.base_result),
        "pure_qk_result_sha256": sha256(args.pure_result),
        "pure_qk_overlay_sha256": pure["overlay_sha256"],
        "mask_sha256": sha256(mask_file(args)),
        "original_parameters": full,
        "base_parameters": base["parameters"],
        "pure_qk_parameters": pure["parameters"],
        "expected_parameters": remaining,
        "parameter_count_delta_vs_pure_qk": remaining - pure["parameters"],
        "expected_fraction_saved": (full - remaining) / full,
        "added_ffn_parameters_removed": blocks * BLOCK * unit,
        "ffn_channels_removed": blocks * BLOCK,
        "block": BLOCK,
        "layer_maximum_removed": max_blocks * BLOCK,
        "within_layer_order": "local FFN direction magnitude times Gaussian activation second moment",
        "cross_layer_allocation": "dynamic allocation of transported coherent plus diagonal prefix risks",
        "calibration_tokens": 0,
        "model_forward_passes": 0,
        "train_steps": 0,
        "layers": records,
    }
    save(profiles_file(args), data)
    print(
        "MATCHED_3_PERCENT",
        remaining,
        "pure",
        pure["parameters"],
        "difference",
        remaining - pure["parameters"],
        flush=True,
    )


def verify_pure(args, plan):
    held = json.loads(args.pure_result.read_text())
    pure = held["development"]["moment3"]
    recorded = args.pure_output / "moment3" / "development" / "summary.json"
    if json.loads(recorded.read_text()) != pure:
        raise ValueError("Published 3% pure Q/K development measurements changed")
    if (
        sha256(args.pure_output / "freeze.json") != pure["freeze_sha256"]
        or sha256(args.pure_output / "moment3" / "overlay" / "overlay.json") != pure["overlay_sha256"]
    ):
        raise ValueError("Published 3% pure Q/K weights or evaluation protocol changed")
    old = json.loads((args.pure_output / "freeze.json").read_text())
    for key in ("teacher_row_hashes", "development", "source_files", "devices", "split_at"):
        if old[key] != plan[key]:
            raise ValueError(f"Frozen reference uses a different native comparison: {key}")
    cohort_hashes = {}
    for cohort in TASKS:
        path = recorded.parent / f"{cohort}.jsonl"
        if not completed(path):
            raise ValueError(f"Missing fixed 3% pure Q/K scores for {cohort}")
        cohort_hashes[cohort] = sha256(path)
    return pure, cohort_hashes


def freeze(args):
    plan = reference_plan(args)
    pure, comparison = verify_pure(args, plan)
    matched = json.loads(profiles_file(args).read_text())
    actual = {
        "source_sha256": plan["source_files"]["source.json"],
        "original_32b_freeze_sha256": plan["original_development_freeze_sha256"],
        "base_overlay_sha256": sha256(args.base_overlay),
        "base_result_sha256": sha256(args.base_result),
        "pure_qk_result_sha256": sha256(args.pure_result),
        "pure_qk_overlay_sha256": pure["overlay_sha256"],
        "mask_sha256": sha256(mask_file(args)),
    }
    if any(matched[key] != value for key, value in actual.items()):
        raise ValueError("Physical allocations and fixed 32B references differ from the matched design")
    plan["modes"] = {
        "matched_ffn": {
            "profile_sha256": sha256(profiles_file(args)),
            "mask_sha256": sha256(mask_file(args)),
            "parameters": matched["expected_parameters"],
            "parameter_delta_vs_pure_qk": matched["parameter_count_delta_vs_pure_qk"],
        }
    }
    plan["pure_qk"] = {
        "result_sha256": actual["pure_qk_result_sha256"],
        "overlay_sha256": actual["pure_qk_overlay_sha256"],
        "development_scores_sha256": comparison,
        "parameters": pure["parameters"],
    }
    plan["base_overlay_sha256"] = actual["base_overlay_sha256"]
    plan["code_sha256"].update(
        {
            name: sha256(PROJECT / name)
            for name in (
                "scripts/olmo32b_ffn_matched3.py",
                "scripts/score_olmo32b_ffn.py",
                "scripts/olmo32b_ffn_group_profiles.py",
                "scripts/olmo32b_ffn_profiles.py",
                "scripts/query_layered_ffn_frontier.py",
                "scripts/query_layered_frontier.py",
                "src/drydistill/weight_moments.py",
                "src/drydistill/width_search.py",
            )
        }
    )
    plan["decision"] = (
        "One FFN design enters both frozen development cohorts. Both upper paired PPL 95% bounds must "
        "be at most 1.02 for admission to the three frozen holdouts. The already-failed pure Q/K model "
        "serves as a direct development comparator."
    )
    return plan


@torch.inference_mode()
def run(args, plan):
    verify_payload(args.source, plan["source_weights"])
    overlay = args.output / "overlay"
    receipt = overlay / "overlay.json"
    if not receipt.exists():
        cfg = argparse.Namespace(**vars(args), profile=profiles_file(args), mask=mask_file(args))
        export(cfg, plan, overlay)
    desc = json.loads(receipt.read_text())
    if desc["mask_sha256"] != sha256(mask_file(args)) or desc["base_overlay_sha256"] != sha256(
        args.base_overlay
    ):
        raise ValueError("Existing physical FFN overlay does not match the frozen construction")
    model = load_variable_sharded(args.source, plan["devices"], plan["split_at"], overlay)
    parameters = sum(p.numel() for p in model.parameters())
    if parameters != plan["modes"]["matched_ffn"]["parameters"]:
        raise ValueError("Physical FFN widths failed the input-derived matched-budget requirement")
    tokenizer = Tokenizer.from_file(str(args.source / "tokenizer.json"))
    dev_inputs = {
        task: (task_inputs(folder, task, tokenizer, PROTOCOL, PROTOCOL, None), PROTOCOL)
        for task, folder in TASKS.items()
    }
    with olmo_rope.olmo_layer_rope(model):
        development = score_cohorts(model, tokenizer, args, plan, "development", dev_inputs)
        paired = {}
        for task, expected in plan["pure_qk"]["development_scores_sha256"].items():
            path = args.pure_output / "moment3" / "development" / f"{task}.jsonl"
            if sha256(path) != expected:
                raise ValueError("Existing 3% pure Q/K comparator rows changed after freezing")
            item = compare(path, args.output / "development" / path.name)
            item["pure_qk_ppl"] = item.pop("teacher_ppl")
            paired[task] = item
        result = {
            "parameters": parameters,
            "pure_qk_parameters": plan["pure_qk"]["parameters"],
            "parameters_delta_vs_pure_qk": parameters - plan["pure_qk"]["parameters"],
            "removed_parameters": plan["source_parameters"] - parameters,
            "overlay_sha256": sha256(receipt),
            "freeze_sha256": sha256(args.output / "freeze.json"),
            "development": development,
            "development_compared_with_pure_qk": paired,
        }
        save(
            args.output / "admission.json",
            {**result, "eligible_for_holdout": development["all_cohorts_pass"]},
        )
        holdout = None
        if development["all_cohorts_pass"]:
            held = {label: (prepare(spec, tokenizer), spec) for label, spec in plan["holdout"].items()}
            holdout = score_cohorts(model, tokenizer, args, plan, "holdout", held)
    save(args.output / "summary.json", {**result, "holdout": holdout})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--base-overlay", type=Path, required=True)
    parser.add_argument("--base-result", type=Path, required=True)
    parser.add_argument("--pure-output", type=Path, required=True)
    parser.add_argument("--pure-result", type=Path, required=True)
    parser.add_argument("--original-freeze", type=Path, required=True)
    parser.add_argument("--development", type=Path, required=True)
    parser.add_argument("--holdout", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=("profile", "freeze", "score"), required=True)
    args = parser.parse_args()
    if args.mode == "profile":
        torch.set_float32_matmul_precision("high")
        profile(args)
    else:
        lock = args.output / "freeze.json"
        with (args.output / "evaluation.lock").open("a") as file:
            fcntl.flock(file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            plan = freeze(args)
            if lock.exists() and json.loads(lock.read_text()) != plan:
                raise ValueError("Original 32B matched-budget design changed after freezing")
            if not lock.exists():
                save(lock, plan)
            if args.mode == "score":
                run(args, plan)
