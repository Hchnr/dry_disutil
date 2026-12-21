"""Admit fixed OLMo 2 students from development and score independently frozen PG-19/C4."""

import argparse
import csv
import json
from pathlib import Path
from types import SimpleNamespace

from olmo2_plane_validation import score

from drydistill.eval_data import sha256
from drydistill.eval_report import read_run
from drydistill.eval_run import save

PROTOCOL = Path("reports/query_compact/olmo2_7b_holdout_freeze.json")


def check_files(root, hashes):
    for name, digest in hashes.items():
        path = root / name
        if sha256(path) != digest:
            raise ValueError(f"Changed frozen file {path}")


def summaries(folder, expected):
    with (folder / "summary.csv").open(newline="") as file:
        rows = {row["name"]: row for row in csv.DictReader(file)}
    if set(rows) != set(expected):
        raise ValueError(f"Unexpected model cohort in {folder}")
    return rows


def read_development(path, plan):
    modes = ("teacher", *plan["modes"])
    development = {}
    receipts = {}
    for task, data in plan["development_tasks"].items():
        task_dir = path / task
        reference = json.loads((Path(data) / "manifest.json").read_text())[task]
        for mode in modes:
            folder = task_dir / mode
            metadata, _ = read_run(folder)
            frozen = plan["teacher_hashes"] if mode == "teacher" else plan["modes"][mode]
            recorded = "source.json" if mode == "teacher" else "mapping.json"
            if (
                metadata["weights_manifest"] != frozen[recorded]
                or metadata["config"] != frozen["config.json"]
                or metadata["data"][task] != reference
                or metadata["protocol"]["loader"] != plan["code_sha256"]["scripts/olmo2_plane_validation.py"]
            ):
                raise ValueError(f"Development run differs from the fixed OLMo 2 study: {folder}")
            receipts[f"{task}/{mode}/collected.json"] = sha256(folder / "collected.json")
        development[task] = summaries(task_dir, modes)
        receipts[f"{task}/summary.csv"] = sha256(task_dir / "summary.csv")
    gate = plan["paired_ratio_upper"]
    admitted = [
        mode
        for mode in plan["modes"]
        if all(float(task_result[mode]["ppl_ratio_ci_hi"]) <= gate for task_result in development.values())
    ]
    return admitted, receipts


def evaluate(args, plan):
    admitted, receipts = read_development(args.development, plan)
    gate = plan["paired_ratio_upper"]
    enrollment = {
        "freeze_sha256": sha256(PROTOCOL),
        "development": receipts,
        "admitted": admitted,
        "upper_ratio": gate,
    }
    path = args.output / "admission.json"
    if path.exists() and json.loads(path.read_text()) != enrollment:
        raise ValueError("Development outputs or candidate admission changed after holdout startup")
    save(path, enrollment)
    if not admitted:
        save(args.output / "decision.json", {"admitted": [], "passed": []})
        return
    students = [args.checkpoints / mode for mode in admitted]
    for checkpoint in students:
        expected = json.loads((checkpoint / "mapping.json").read_text())["model_sha256"]
        if sha256(checkpoint / "model.safetensors") != expected:
            raise ValueError(f"Changed student model weights {checkpoint}")
    scored = {}
    for label, spec in plan["cohorts"].items():
        output = args.output / label
        config = SimpleNamespace(
            teacher=Path(plan["teacher"]),
            device=plan["runtime"]["device"],
            students=students,
            task=spec["task"],
            data=Path(spec["data"]),
            output=output,
        )
        score(config)
        scored[label] = summaries(output, ["teacher", *admitted])
    passed = [
        mode
        for mode in admitted
        if all(float(task_result[mode]["ppl_ratio_ci_hi"]) <= gate for task_result in scored.values())
    ]
    save(args.output / "decision.json", {"admitted": admitted, "passed": passed, "cohorts": scored})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", type=Path, required=True)
    parser.add_argument("--development", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--check-frozen", action="store_true")
    args = parser.parse_args()
    plan = json.loads(PROTOCOL.read_text())
    if sha256(args.output / "freeze.json") != sha256(PROTOCOL):
        raise ValueError("Independent OLMo 2 protocol changed after freezing")
    check_files(Path("."), plan["code_sha256"])
    check_files(Path(plan["teacher"]), plan["teacher_hashes"])
    for mode, hashes in plan["modes"].items():
        check_files(args.checkpoints / mode, hashes)
    for spec in plan["cohorts"].values():
        check_files(
            Path(spec["data"]),
            {
                "manifest.json": spec["manifest_sha256"],
                f"{spec['task']}.jsonl": spec["corpus_sha256"],
            },
        )
    if not args.check_frozen:
        evaluate(args, plan)


if __name__ == "__main__":
    main()
