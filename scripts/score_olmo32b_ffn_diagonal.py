"""Score fixed main and stress FFN masks built from genuine diagonal GQA propagation."""

import argparse
import fcntl
import gc
import json
from pathlib import Path

import torch
from score_olmo32b_ffn import export, load_variable_sharded, score_cohorts
from score_olmo32b_gqa_frontier import compare
from score_olmo32b_gqa_frontier import plan as reference_plan
from score_sharded_olmo_qk import PROTOCOL, TASKS, completed, verify_payload
from score_sharded_olmo_qk_holdout import prepare
from tokenizers import Tokenizer

from drydistill import olmo_rope
from drydistill.eval_data import sha256
from drydistill.eval_run import save, task_inputs

PROJECT = Path(__file__).resolve().parents[1]
MODES = ("diagonal_local", "diagonal_dual")


def reference_directories(args, mode):
    if mode == "diagonal_local":
        return {"development": args.full_output / "development", "holdout": args.full_output / "holdout"}
    return {"development": args.stress_output / "grouped" / "development"}


def freeze(args):
    plan = reference_plan(args)
    base = json.loads(args.base_result.read_text())["holdout"]
    full = json.loads(args.full_result.read_text())
    stress_results = json.loads(args.stress_result.read_text())
    stress = stress_results["variants"]["grouped"]
    old_widths = [r["width"] for r in json.loads(args.full_profile.read_text())["layers"]]
    if (
        not base["all_cohorts_pass"]
        or base["overlay_sha256"] != sha256(args.base_overlay)
        or not full["holdout"]["all_cohorts_pass"]
        or full["overlay_sha256"] != sha256(args.full_output / "overlay" / "overlay.json")
        or full["freeze_sha256"] != sha256(args.full_output / "freeze.json")
        or stress["overlay_sha256"] != sha256(args.stress_output / "grouped" / "overlay" / "overlay.json")
        or stress_results["freeze_sha256"] != sha256(args.stress_output / "freeze.json")
    ):
        raise ValueError("The verified 32B physical anchors must agree with the original method records")
    refs = {}
    for mode in MODES:
        refs[mode] = {}
        for stage, folder in reference_directories(args, mode).items():
            labels = TASKS if stage == "development" else plan["holdout"]
            refs[mode][stage] = {}
            for label in labels:
                raw = folder / f"{label}.jsonl"
                if not completed(raw):
                    raise ValueError(f"Frozen weight-method comparison is missing {raw}")
                refs[mode][stage][label] = sha256(raw)
    modes = {}
    for mode in MODES:
        path = args.output / f"{mode}_profile.json"
        source = json.loads(path.read_text())
        mask = args.output / f"{mode}_mask.safetensors"
        if (
            source["mode"] != mode
            or source["base_overlay_sha256"] != base["overlay_sha256"]
            or source["source_sha256"] != plan["source_files"]["source.json"]
            or source["original_32b_freeze_sha256"] != plan["original_development_freeze_sha256"]
            or source["full_3pct_result_sha256"] != sha256(args.full_result)
            or source["full_3pct_mask_sha256"] != sha256(args.full_output / "mask.safetensors")
            or source["mask_sha256"] != sha256(mask)
            or source["timing_sha256"] != sha256(args.output / "timing.json")
        ):
            raise ValueError(f"Candidate {mode} differs from the fixed diagonal 32B experiment")
        widths = [r["width"] for r in source["layers"]]
        if mode == "diagonal_local" and (
            widths != old_widths or source["expected_parameters"] != full["parameters"]
        ):
            raise ValueError("Local diagonal comparison must keep every original FFN layer width")
        if mode == "diagonal_dual" and source["expected_parameters"] != stress_results["parameters"]:
            raise ValueError("Dual diagonal stress candidate must match the original 3.313% parameter budget")
        modes[mode] = {
            "profile_sha256": sha256(path),
            "mask_sha256": sha256(mask),
            "parameters": source["expected_parameters"],
            "widths": widths,
        }
    plan["modes"] = modes
    plan["base_overlay_sha256"] = base["overlay_sha256"]
    plan["comparison_row_hashes"] = refs
    plan["reference_summary_hashes"] = {
        "full_3pct": sha256(args.full_result),
        "grouped_3313pct": sha256(args.stress_result),
    }
    plan["timing_sha256"] = sha256(args.output / "timing.json")
    plan["code_sha256"].update(
        {
            name: sha256(PROJECT / name)
            for name in (
                "scripts/score_olmo32b_ffn_diagonal.py",
                "scripts/olmo32b_ffn_diagonal.py",
                "scripts/olmo2_ffn_diagonal_propagation.py",
                "scripts/score_olmo32b_ffn.py",
                "scripts/olmo32b_ffn_profiles.py",
                "src/drydistill/weight_moments.py",
                "scripts/query_layered_ffn_frontier.py",
                "src/drydistill/width_search.py",
            )
        }
    )
    plan["decision"] = (
        "The same teacher PPL ratio 1.02 upper bound must be satisfied on both frozen development cohorts for "
        "each candidate to independently qualify for all three frozen holdouts. Use matched physical budget "
        "comparisons to separately describe the effects of changing the weight selection."
    )
    return plan


def compare_reference(args, config, plan, mode, stage):
    if stage not in plan["comparison_row_hashes"][mode]:
        return {}
    parent = reference_directories(args, mode)[stage]
    result = {}
    for label, expected in plan["comparison_row_hashes"][mode][stage].items():
        raw = parent / f"{label}.jsonl"
        if sha256(raw) != expected:
            raise ValueError("Existing matched weight-method reference changed after freezing")
        row = compare(raw, config.output / stage / raw.name)
        row["reference_ppl"] = row.pop("teacher_ppl")
        result[label] = row
    return result


@torch.inference_mode()
def run(args, plan):
    verify_payload(args.source, plan["source_weights"])
    tokenizer = Tokenizer.from_file(str(args.source / "tokenizer.json"))
    dev = {
        task: (task_inputs(folder, task, tokenizer, PROTOCOL, PROTOCOL, None), PROTOCOL)
        for task, folder in TASKS.items()
    }
    outcomes = {}
    for mode in MODES:
        cfg = argparse.Namespace(
            **{
                **vars(args),
                "output": args.output / mode,
                "profile": args.output / f"{mode}_profile.json",
                "mask": args.output / f"{mode}_mask.safetensors",
            }
        )
        overlay = cfg.output / "overlay"
        receipt = overlay / "overlay.json"
        if not receipt.exists():
            print("Exporting purely diagonal 32B FFN variant", mode, flush=True)
            export(cfg, plan, overlay)
        desc = json.loads(receipt.read_text())
        if (
            desc["mask_sha256"] != plan["modes"][mode]["mask_sha256"]
            or desc["base_overlay_sha256"] != plan["base_overlay_sha256"]
            or desc["ffn_widths"] != plan["modes"][mode]["widths"]
        ):
            raise ValueError("The physical diagonal overlay differs from its locked width and axis mask")
        print("Scoring purely diagonal 32B FFN variant", mode, flush=True)
        model = load_variable_sharded(args.source, plan["devices"], plan["split_at"], overlay)
        count = sum(p.numel() for p in model.parameters())
        if count != plan["modes"][mode]["parameters"]:
            raise ValueError("Strict physical parameter count differs from the frozen budgets")
        with olmo_rope.olmo_layer_rope(model):
            development = score_cohorts(model, tokenizer, cfg, plan, "development", dev)
            result = {
                "parameters": count,
                "removed_parameters": plan["source_parameters"] - count,
                "overlay_sha256": sha256(receipt),
                "development": development,
                "development_vs_same_budget": compare_reference(args, cfg, plan, mode, "development"),
            }
            save(cfg.output / "admission.json", result)
            holdout = None
            if development["all_cohorts_pass"]:
                held = {label: (prepare(spec, tokenizer), spec) for label, spec in plan["holdout"].items()}
                holdout = score_cohorts(model, tokenizer, cfg, plan, "holdout", held)
            result["holdout"] = holdout
            if holdout is not None:
                result["holdout_vs_same_budget"] = compare_reference(args, cfg, plan, mode, "holdout")
        save(cfg.output / "summary.json", result)
        outcomes[mode] = result
        del model
        gc.collect()
        torch.cuda.empty_cache()
    save(
        args.output / "summary.json",
        {"freeze_sha256": sha256(args.output / "freeze.json"), "variants": outcomes},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--development", type=Path, required=True)
    parser.add_argument("--holdout", type=Path, required=True)
    parser.add_argument("--base-overlay", type=Path, required=True)
    parser.add_argument("--base-result", type=Path, required=True)
    parser.add_argument("--full-output", type=Path, required=True)
    parser.add_argument("--full-result", type=Path, required=True)
    parser.add_argument("--full-profile", type=Path, required=True)
    parser.add_argument("--stress-output", type=Path, required=True)
    parser.add_argument("--stress-result", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--freeze-only", action="store_true")
    args = parser.parse_args()
    path = args.output / "freeze.json"
    with (args.output / "evaluation.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan = freeze(args)
        if path.exists() and json.loads(path.read_text()) != plan:
            raise ValueError("The diagonal experiment has changed since preregistration")
        if not path.exists():
            save(path, plan)
        if not args.freeze_only:
            run(args, plan)
