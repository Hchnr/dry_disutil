"""Collect reviewable metrics and checksums, without publishing weights or question text."""

import argparse
import csv
import hashlib
import json
import shutil
from pathlib import Path

from drydistill.eval_data import COMMON
from drydistill.eval_report import read_run


def read(path):
    return json.loads(path.read_text())


def table(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def copy(src, dst):
    dst.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst / src.name)


def package_paired(family, src, dst):
    """Keep enough data to reproduce paired intervals without shipping prompts or weights."""
    dst.mkdir(parents=True, exist_ok=True)
    tables, ids = {}, {}
    for target in sorted(src.glob("*/collected.json")):
        meta, tasks = read_run(target.parent)
        for task in [*COMMON, "wiki_test"]:
            data = tasks[task]
            current = [r["id"] for r in data]
            if task not in tables:
                ids[task] = current
                tables[task] = [{"index": i} for i in range(len(data))]
            if ids[task] != current:
                raise ValueError(f"Unpaired records: {target}/{task}")
            for row, record in zip(tables[task], data, strict=True):
                if task == "wiki_test":
                    if row.setdefault("tokens", record["tokens"]) != record["tokens"]:
                        raise ValueError(f"Different document lengths: {target}")
                    row[meta["alias"]] = record["nll"]
                else:
                    row[meta["alias"]] = int(record["correct"])
    for task, rows in tables.items():
        table(dst / f"{family}_{task}.csv", rows)


def package(family):
    root = Path("reports")
    (root / "provenance").mkdir(parents=True, exist_ok=True)
    evaluated = Path("results/eval")
    package_paired(family, evaluated / family, root / "paired")
    local = Path("results/s")
    models = ["qwen", "qwen-instruct"] if family == "s" else ["olmo-math", "olmo-code", "olmo-base"]
    name = "qwen" if family == "s" else "olmo"
    for base in (f"{family}_vs_{models[0 if family == 's' else 2]}.csv", f"{family}_contrasts.csv"):
        copy(evaluated / base, root)
    for model in models[: 1 if family == "s" else 2]:
        for filename in ("m1.json", "summary.md", "gain.svg"):
            copy(local / model / filename, root / model)
    copy(Path("results/m0") / name / "meta.json", root / name)
    for stage in ("eval", "diagnostics"):
        shutil.copyfile(f"data/{stage}/manifest.json", root / "provenance" / f"{stage}.json")

    rows = []
    if family == "s":
        for path in (
            local / "depth.md",
            local / "verify.json",
            local / "cost-replay.json",
            local / "qwen/screen.json",
            local / "qwen/experimental-bound.json",
        ):
            copy(path, root / "qwen")
        for path in sorted(Path("artifacts/s").glob("*/mapping.json")):
            data = read(path)
            keys = [
                "name",
                "parameters",
                "width",
                "calibration_segments",
                "calibration_tokens",
                "forward_passes",
                "backward_steps",
                "seconds_statistics",
                "seconds_transform_including_shared_work",
                "seconds_export_and_hash",
                "model_sha256",
            ]
            rows.append({key: data[key] for key in keys})
        if len(rows) != 22:
            raise ValueError("Expected 22 S students")
    else:
        for path in (
            Path("results/f/summary.json"),
            Path("results/f/delta_norms.json"),
            Path("results/generation/gate.json"),
        ):
            copy(path, root / "olmo")
        for path in sorted(Path("artifacts/f").glob("*/fusion.json")):
            data = read(path)
            keys = [
                "total_parameters",
                "sample_tokens",
                "sample_forward_passes",
                "gradient_steps",
                "mapping_and_write_seconds",
                "shared_pair_scoring_seconds",
                "batch_peak_gpu_bytes",
                "batch_seconds",
            ]
            row = {"name": path.parent.name, **{key: data[key] for key in keys}}
            row["threshold_seconds"] = data.get("threshold_seconds", 0)
            row["batch_methods"] = ",".join(data["batch_methods"])
            row["sha256_manifest"] = hashlib.sha256(path.read_bytes()).hexdigest()
            rows.append(row)
        if len(rows) < 11:
            raise ValueError("Missing F students")
    table(root / f"{family}_construction.csv", rows)
    checks = []
    for model in read(Path("configs/models.json")):
        path = Path("data/models") / model / "source.json"
        if not path.is_file():
            continue
        info = read(path)
        for entry in info["entries"]:
            if entry["path"].endswith((".safetensors", ".bin")):
                checks.append(
                    {
                        "alias": model,
                        "repo": info["repo"],
                        "revision": info["revision"],
                        "file": entry["path"],
                        "bytes": entry["size"],
                        "sha256": entry["lfs"]["oid"],
                    }
                )
    table(root / "provenance/checkpoints.csv", checks)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("family", choices=["s", "f"])
    package(p.parse_args().family)
