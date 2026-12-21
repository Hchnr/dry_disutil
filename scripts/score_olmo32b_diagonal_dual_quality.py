"""Reuse the same frozen general-quality teacher cache for the 3.313229% stress student."""

import argparse
import json
import shutil
from pathlib import Path

from score_olmo32b_diagonal_quality import cache_receipt
from score_olmo32b_quality import EXPERIMENT, evaluate, write_json

from drydistill.eval_data import sha256

MAIN_REPORT = Path("reports/query_compact/32b_diagonal_general_quality")
MAIN_RESULTS = Path("results/olmo32b_diagonal_general_quality")
ALIAS = "diagonal_dual"


def freeze(args):
    baseline = MAIN_REPORT / "protocol.json"
    original = json.loads(baseline.read_text())
    if args.devices != original["candidate_devices"]:
        raise ValueError("Use the GPU pair already replay-checked by the main diagonal run")
    replay = MAIN_REPORT / "teacher_device_replay.json"
    original_replay = json.loads(replay.read_text())
    if original_replay["replay_devices"] != args.devices:
        raise ValueError("The same teacher device replay must apply to the stress candidate")
    root = EXPERIMENT / "ffn_diagonal" / ALIAS
    overlay = root / "overlay"
    result = root / "summary.json"
    design = root.parent / "freeze.json"
    published = Path("reports/query_compact/32b_ffn_diagonal_freeze.json")
    qualification = json.loads(result.read_text())
    candidate = json.loads(design.read_text())["modes"][ALIAS]
    desc = json.loads((overlay / "overlay.json").read_text())
    digest = sha256(overlay / "overlay.json")
    if (
        not qualification["holdout"]["all_cohorts_pass"]
        or digest != qualification["overlay_sha256"]
        or sha256(design) != sha256(published)
        or desc["mask_sha256"] != candidate["mask_sha256"]
        or desc["ffn_widths"] != candidate["widths"]
        or qualification["parameters"] != 31_165_551_616
    ):
        raise ValueError("The stress candidate must be the exact admitted 3.313229% physical overlay")
    plan = {
        key: original[key]
        for key in (
            "source",
            "split_at",
            "selection",
            "settings",
            "datasets",
            "scorer",
            "gate",
            "candidate_devices",
            "teacher_cache_from",
            "teacher_cache_hashes",
        )
    }
    teacher = original["frozen_files"]["teacher"]
    plan.update(
        {
            "overlay_path": str(overlay),
            "model_paths": {"teacher": original["source"], ALIAS: str(overlay)},
            "parameters": {"teacher": original["parameters"]["teacher"], ALIAS: qualification["parameters"]},
            "frozen_files": {"teacher": teacher, ALIAS: {**teacher, "overlay.json": {"sha256": digest}}},
            "main_diagonal_protocol": {"path": str(baseline), "sha256": sha256(baseline)},
            "physical_holdout": {"path": str(result), "sha256": sha256(result)},
            "physical_design": {"path": str(design), "sha256": sha256(design)},
            "same_device_teacher_replay": {"path": str(replay), "sha256": sha256(replay)},
        }
    )
    plan["scorer"]["scripts/score_olmo32b_diagonal_dual_quality.py"] = sha256(__file__)
    args.report.mkdir(parents=True, exist_ok=False)
    shutil.copytree(MAIN_RESULTS / "inputs", args.results / "inputs")
    for task, spec in plan["datasets"].items():
        if sha256(args.results / "inputs" / f"{task}.jsonl") != spec["file"]["sha256"]:
            raise ValueError(f"Changed frozen general-task cohort {task}")
        source = MAIN_RESULTS / task / "teacher"
        if cache_receipt(source, task) != plan["teacher_cache_hashes"][task]:
            raise ValueError(f"Changed shared general-task teacher rows for {task}")
        shutil.copytree(source, args.results / task / "teacher")
    write_json(args.report / "protocol.json", plan)


def run(args):
    frozen = json.loads((args.report / "protocol.json").read_text())
    if args.devices != frozen["candidate_devices"]:
        raise ValueError("The fixed comparison must use the already replay-checked GPU pair")
    for key in (
        "main_diagonal_protocol",
        "physical_holdout",
        "physical_design",
        "same_device_teacher_replay",
    ):
        receipt = frozen[key]
        if sha256(receipt["path"]) != receipt["sha256"]:
            raise ValueError(f"Changed shared quality witness {key}")
    for task in frozen["datasets"]:
        if cache_receipt(args.results / task / "teacher", task) != frozen["teacher_cache_hashes"][task]:
            raise ValueError(f"Changed copied teacher cache for {task}")
    evaluate(args)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "evaluate"))
    parser.add_argument(
        "--report", type=Path, default=Path("reports/query_compact/32b_diagonal_dual_general_quality")
    )
    parser.add_argument("--results", type=Path, default=Path("results/olmo32b_diagonal_dual_general_quality"))
    parser.add_argument("--devices", nargs=2, default=["cuda:0", "cuda:1"])
    args = parser.parse_args()
    (freeze if args.action == "freeze" else run)(args)
