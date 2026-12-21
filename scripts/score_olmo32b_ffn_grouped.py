"""Score two fixed equal-width 32B FFN masks using the proven native sharded scorer."""

import argparse
import fcntl
import gc
import json
from pathlib import Path

import torch
from score_olmo32b_ffn import export, load_variable_sharded, score_cohorts
from score_olmo32b_gqa_frontier import plan as reference_plan
from score_sharded_olmo_qk import PROTOCOL, TASKS, verify_payload
from score_sharded_olmo_qk_holdout import prepare
from tokenizers import Tokenizer

from drydistill import olmo_rope
from drydistill.eval_data import sha256
from drydistill.eval_run import save, task_inputs

PROJECT = Path(__file__).resolve().parents[1]
MODES = ("grouped", "local_order")


def profile_path(args, mode):
    return args.output / f"{mode}_profile.json"


def mask_path(args, mode):
    return args.output / f"{mode}_mask.safetensors"


def freeze(args):
    plan = reference_plan(args)
    base = json.loads(args.base_result.read_text())["holdout"]
    if not base["all_cohorts_pass"] or base["overlay_sha256"] != sha256(args.base_overlay):
        raise ValueError("Use the locked 1.703% anchor for both variants")
    widths = None
    target = None
    modes = {}
    for mode in MODES:
        path = profile_path(args, mode)
        record = json.loads(path.read_text())
        if (
            mode != record["mode"]
            or record["mask_sha256"] != sha256(mask_path(args, mode))
            or record["source_sha256"] != plan["source_files"]["source.json"]
            or record["original_32b_freeze_sha256"] != plan["original_development_freeze_sha256"]
            or record["base_overlay_sha256"] != base["overlay_sha256"]
            or record["base_result_sha256"] != sha256(args.base_result)
        ):
            raise ValueError(f"Proposed mask or source provenance differs for {mode}")
        actual = [r["width"] for r in record["layers"]]
        if widths is not None and (widths != actual or record["expected_parameters"] != target):
            raise ValueError("The causal control must have identical per-layer widths")
        widths = actual
        target = record["expected_parameters"]
        modes[mode] = {"mask_sha256": record["mask_sha256"], "profile_sha256": sha256(path)}
    if len({entry["mask_sha256"] for entry in modes.values()}) != len(modes):
        raise ValueError("The fixed comparison needs different channel assignments")
    plan["modes"] = modes
    plan["fixed_identical_ffn_widths"] = widths
    plan["identical_physical_parameters"] = target
    plan["base_overlay_sha256"] = base["overlay_sha256"]
    plan["base_result_sha256"] = sha256(args.base_result)
    plan["code_sha256"].update(
        {
            name: sha256(PROJECT / name)
            for name in (
                "scripts/score_olmo32b_ffn_grouped.py",
                "scripts/olmo32b_ffn_group_profiles.py",
                "scripts/score_olmo32b_ffn.py",
                "scripts/olmo32b_ffn_profiles.py",
                "scripts/query_layered_ffn_frontier.py",
                "scripts/query_layered_frontier.py",
                "src/drydistill/weight_moments.py",
                "src/drydistill/width_search.py",
            )
        }
    )
    plan["decision"] = (
        "Score each frozen matched-width variant on both original development sets. Any variant with paired 95% "
        "PPL ratio upper endpoint above 1.02 on either development set does not enter holdout. Apply the same "
        "1.02 criterion separately to each of the original three holdout cohorts for every qualifying variant."
    )
    return plan


def configuration(args, mode):
    values = dict(vars(args))
    values["output"] = args.output / mode
    values["mask"] = mask_path(args, mode)
    values["profile"] = profile_path(args, mode)
    return argparse.Namespace(**values)


def load_variant(config, plan):
    path = config.output / "overlay"
    receipt = path / "overlay.json"
    row = json.loads(receipt.read_text())
    if (
        row["base_overlay_sha256"] != plan["base_overlay_sha256"]
        or row["mask_sha256"] != sha256(config.mask)
        or row["ffn_widths"] != plan["fixed_identical_ffn_widths"]
    ):
        raise ValueError(f"Saved overlay does not match the frozen matched-width design: {path}")
    model = load_variable_sharded(config.source, plan["devices"], plan["split_at"], path)
    if sum(p.numel() for p in model.parameters()) != plan["identical_physical_parameters"]:
        raise ValueError(f"Actual physical parameter count changed at {path}")
    return model, receipt


@torch.inference_mode()
def run(args, plan):
    verify_payload(args.source, plan["source_weights"])
    for mode in MODES:
        cfg = configuration(args, mode)
        path = cfg.output / "overlay"
        if not (path / "overlay.json").exists():
            print("Building fixed equal-width FFN variant", mode, flush=True)
            export(cfg, plan, path)
    tokenizer = Tokenizer.from_file(str(args.source / "tokenizer.json"))
    development = {
        task: (task_inputs(folder, task, tokenizer, PROTOCOL, PROTOCOL, None), PROTOCOL)
        for task, folder in TASKS.items()
    }
    results = {}
    for mode in MODES:
        cfg = configuration(args, mode)
        print("Scoring fixed equal-width FFN development", mode, flush=True)
        model, receipt = load_variant(cfg, plan)
        with olmo_rope.olmo_layer_rope(model):
            dev = score_cohorts(model, tokenizer, cfg, plan, "development", development)
        del model
        gc.collect()
        torch.cuda.empty_cache()
        results[mode] = {"development": dev, "holdout": None, "overlay_sha256": sha256(receipt)}
        print("Fixed equal-width FFN development complete", mode, dev, flush=True)
    admitted = [mode for mode in MODES if results[mode]["development"]["all_cohorts_pass"]]
    save(args.output / "admission.json", {"admitted": admitted, "variants": results})
    if admitted:
        cohorts = {label: (prepare(spec, tokenizer), spec) for label, spec in plan["holdout"].items()}
        for mode in admitted:
            cfg = configuration(args, mode)
            print("Scoring fixed equal-width FFN holdout", mode, flush=True)
            model, _ = load_variant(cfg, plan)
            with olmo_rope.olmo_layer_rope(model):
                results[mode]["holdout"] = score_cohorts(model, tokenizer, cfg, plan, "holdout", cohorts)
            del model
            gc.collect()
            torch.cuda.empty_cache()
    count = plan["identical_physical_parameters"]
    save(
        args.output / "summary.json",
        {
            "parameters": count,
            "removed_parameters": plan["source_parameters"] - count,
            "freeze_sha256": sha256(args.output / "freeze.json"),
            "admitted": admitted,
            "variants": results,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--development", type=Path, required=True)
    parser.add_argument("--holdout", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--base-overlay", type=Path, required=True)
    parser.add_argument("--base-result", type=Path, required=True)
    parser.add_argument("--freeze-only", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / "freeze.json"
    with (args.output / "evaluation.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        protocol = freeze(args)
        if path.exists() and json.loads(path.read_text()) != protocol:
            raise ValueError("Matched-width protocol or inputs changed after freezing")
        if not path.exists():
            save(path, protocol)
        if not args.freeze_only:
            run(args, protocol)
