"""Audit development scores, physical parameters, and matched-budget Q/K contrasts."""

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
from safetensors import safe_open

from drydistill.eval_data import sha256
from drydistill.eval_report import interval, paired_ppl, read_run
from drydistill.single_export import file_hash
from drydistill.single_probe import dump

TASKS = ("wiki_pg19_validation", "wiki_c4_validation")
TEACHER_PARAMETERS = 7298011136
LOADER = "e19ff31efa63ffc736df25f022367a95cad0e307cd88c99d17c8f8c84535736c"


def audit_checkpoint(path, manifest, expected_usage=(0, 0, 0)):
    cfg = json.loads((path / "config.json").read_text())
    h, layers = cfg["hidden_size"], cfg["num_hidden_layers"]
    widths = cfg.get("intermediate_sizes", [cfg["intermediate_size"]] * layers)
    if len(widths) != layers or any(width <= 0 for width in widths):
        raise ValueError(f"Invalid FFN width metadata for {path}")
    if expected_usage is not None:
        usage = tuple(manifest[field] for field in ("calibration_tokens", "forward_passes", "backward_steps"))
        if usage != expected_usage:
            raise ValueError(f"Unexpected data use for {path}")
    with safe_open(path / "model.safetensors", framework="pt", device="cpu") as model:
        keys = model.keys()
        count = sum(math.prod(model.get_slice(k).get_shape()) for k in keys)
        if count != manifest["parameters"]:
            raise ValueError(f"Physical parameter count differs for {path}")
        for i, width in enumerate(widths):
            for name, label in (("q", "compact_query"), ("k", "compact_key")):
                row = cfg[label][i]
                expected = len(row["keep"]) + row["rank"] if row else h
                key = f"model.layers.{i}.self_attn.{name}_proj.weight"
                if model.get_slice(key).get_shape() != [expected, h]:
                    raise ValueError(f"Incorrect physical Q/K shape for {path}:{key}")
            for projection, shape in (("gate", [width, h]), ("up", [width, h]), ("down", [h, width])):
                key = f"model.layers.{i}.mlp.{projection}_proj.weight"
                if model.get_slice(key).get_shape() != shape:
                    raise ValueError(f"Incorrect physical FFN shape for {path}:{key}")
    mean, remainder = divmod(sum(widths), layers)
    return mean + remainder / layers if remainder else mean


def relative(current, baseline):
    tokens = sum(row["tokens"] for row in current)
    ppl = math.exp(sum(row["nll"] for row in current) / tokens)
    base_ppl = math.exp(sum(row["nll"] for row in baseline) / tokens)
    low, high = interval(paired_ppl(current, baseline, 10_000, np.random.default_rng(20261218)))
    return ppl, 100 * (ppl / base_ppl - 1), 100 * (low - 1), 100 * (high - 1)


def checked_rows(path, reference, task, checkpoint, manifest):
    metadata, result = read_run(path)
    ref, truth = reference
    for key in ("protocol", "tokenizer_sha256", "data"):
        if metadata[key] != ref[key]:
            raise ValueError(f"Unpaired protocol at {path}")
    accepted = {LOADER, sha256("src/drydistill/width_search.py")}
    structure = metadata.get("structure_loader", {})
    if structure.get("width_search") not in accepted:
        raise ValueError(f"No known corrected loader at {path}")
    if metadata["parameters"] != manifest["parameters"] or ref["parameters"] != TEACHER_PARAMETERS:
        raise ValueError(f"Unexpected loaded parameter count at {path}")
    if not all(metadata["source_hashes"][file] == sha256(checkpoint / file) for file in ("config.json", "mapping.json")):
        raise ValueError(f"Fingerprint changed for {checkpoint}")
    if [row["id"] for row in result[task]] != [row["id"] for row in truth[task]]:
        raise ValueError(f"Document IDs differ at {path}")
    return result[task], structure


def save(path, rows):
    with path.open("w", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def run(args):
    rows, paired, records = [], [], {}
    for base in args.results:
        for folder in sorted(base.iterdir()):
            if not folder.is_dir():
                continue
            name = folder.name
            path = args.artifacts / name
            manifest = json.loads((path / "mapping.json").read_text())
            width = audit_checkpoint(path, manifest)
            params = manifest["parameters"]
            statuses, example = [], []
            for task in TASKS:
                folder_task = folder / task
                reference = read_run(folder_task / "teacher")
                current, fingerprints = checked_rows(folder_task / name, reference, task, path, manifest)
                ppl, delta, low, high = relative(current, reference[1][task])
                status = "pass" if high <= 2 else "fail" if low > 2 else "inconclusive"
                statuses.append(status)
                records[name, task] = current
                example.append({
                    "name": name, "task": task, "parameters": params, "ffn_width": width,
                    "reduction_percent": 100 * (1 - params / TEACHER_PARAMETERS),
                    "documents": len(current), "calibration_tokens": manifest["calibration_tokens"],
                    "ppl": ppl, "delta_ppl_percent": delta, "ci_low_percent": low, "ci_high_percent": high,
                    "task_status": status, "model_sha256": manifest["model_sha256"],
                    "loader_sha256": fingerprints["width_search"],
                })
            joint = "fail" if "fail" in statuses else "pass" if all(x == "pass" for x in statuses) else "inconclusive"
            rows.extend({**row, "joint_status": joint} for row in example)
    for row in rows:
        name, task = row["name"], row["task"]
        if not name.startswith("plane_") or row["parameters"] != 6932262912:
            continue
        for baseline in ("g045_ffn10880", "plane_r1_ffn10880"):
            if name == baseline:
                continue
            _, delta, low, high = relative(records[name, task], records[baseline, task])
            paired.append({
                "name": name, "task": task, "reference": baseline, "delta_ppl_percent": delta,
                "ci_low_percent": low, "ci_high_percent": high,
            })
    args.output.mkdir(parents=True, exist_ok=True)
    save(args.output / "frontier_development.csv", rows)
    save(args.output / "frontier_paired.csv", paired)


def freeze(args, name):
    """Fix one passing development candidate and all held-out input hashes before scoring."""
    folder = next(base / name for base in args.results if (base / name).is_dir())
    path = args.artifacts / name
    manifest = json.loads((path / "mapping.json").read_text())
    width = audit_checkpoint(path, manifest)
    verified = {}
    for task in TASKS:
        parent = folder / task
        reference = read_run(parent / "teacher")
        current, loader = checked_rows(parent / name, reference, task, path, manifest)
        ppl, delta, low, high = relative(current, reference[1][task])
        if high > 2:
            raise ValueError(f"{name} has not passed the declared +2% gate on {task}")
        verified[task] = {"ppl": ppl, "ppl_increase_percent": delta,
                          "confidence_interval_percent": [low, high], "loader": loader}
    reduction = 100 * (1 - manifest["parameters"] / TEACHER_PARAMETERS)
    if reduction < 4.8:
        raise ValueError("This confirmation is reserved for candidates near the 5% target")
    model_digest = file_hash(path / "model.safetensors")
    if model_digest != manifest["model_sha256"]:
        raise ValueError("Candidate weights changed before confirmation")
    data = {}
    for directory, task in ((args.confirm_pg19, "wiki_pg19_test"), (args.confirm_c4, "wiki_c4_confirmation")):
        meta = json.loads((directory / "manifest.json").read_text())[task]
        if meta["sha256"] != sha256(directory / f"{task}.jsonl"):
            raise ValueError(f"Confirmation input changed for {task}")
        data[task] = {"item_file": str(directory / f"{task}.jsonl"), **meta}
    record = {
        "model": str(path), "parameters": manifest["parameters"], "teacher_parameters": TEACHER_PARAMETERS,
        "reduction_percent": reduction, "ffn_width": width,
        "model_sha256": model_digest, "config_sha256": sha256(path / "config.json"),
        "mapping_sha256": sha256(path / "mapping.json"),
        "source_sha256": sha256("data/models/olmo-base/source.json"),
        "development": verified, "confirmation_data": data,
        "qualification": {"upper_95_paired_ppl_increase_percent": 2, "paired_bootstrap_seed": 20261218,
                          "paired_bootstrap_replicates": 10_000},
    }
    output = args.output / "frontier_confirmation_freeze.json"
    if output.exists() and json.loads(output.read_text()) != record:
        raise ValueError("A different frontier confirmation is already frozen")
    dump(output, record)


def confirmation(args):
    fixed = json.loads((args.output / "frontier_confirmation_freeze.json").read_text())
    checkpoint = Path(fixed["model"])
    manifest = json.loads((checkpoint / "mapping.json").read_text())
    if manifest["model_sha256"] != fixed["model_sha256"]:
        raise ValueError("Confirmation weights differ from the frozen model")
    rows, per_document = [], []
    for task, data in fixed["confirmation_data"].items():
        folder = args.confirmation_results / task
        reference = read_run(folder / "teacher")
        if reference[0]["data"][task]["sha256"] != data["sha256"]:
            raise ValueError(f"Confirmation inputs differ for {task}")
        current, loader = checked_rows(folder / checkpoint.name, reference, task, checkpoint, manifest)
        ppl, delta, low, high = relative(current, reference[1][task])
        status = "pass" if high <= 2 else "fail" if low > 2 else "inconclusive"
        per_document.extend({
            "task": task, "id": student["id"], "tokens": student["tokens"],
            "teacher_nll": teacher["nll"], "student_nll": student["nll"],
        } for student, teacher in zip(current, reference[1][task], strict=True))
        rows.append({
            "task": task, "parameters": fixed["parameters"], "reduction_percent": fixed["reduction_percent"],
            "documents": len(current), "teacher_ppl": math.exp(
                sum(row["nll"] for row in reference[1][task]) / sum(row["tokens"] for row in current)
            ),
            "student_ppl": ppl, "delta_ppl_percent": delta, "ci_low_percent": low, "ci_high_percent": high,
            "status": status, "loader_sha256": loader["width_search"], "input_sha256": data["sha256"],
        })
    save(args.output / "frontier_confirmation.csv", rows)
    save(args.output / "frontier_confirmation_per_document.csv", per_document)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, nargs="+", default=[
        Path("results/query_compact_frontier_scalar"), Path("results/query_compact_frontier_plane"),
    ])
    parser.add_argument("--artifacts", type=Path, default=Path("/tmp/dry_disutil_20261218/query_frontier"))
    parser.add_argument("--output", type=Path, default=Path("reports/query_compact"))
    parser.add_argument("--confirm-pg19", type=Path, default=Path("data/pg19"))
    parser.add_argument("--confirm-c4", type=Path, default=Path("data/query_frontier_confirmation"))
    parser.add_argument("--confirmation-results", type=Path, default=Path("results/query_compact_frontier_confirmation"))
    parser.add_argument("--freeze-candidate")
    parser.add_argument("--confirmation", action="store_true")
    args = parser.parse_args()
    if args.freeze_candidate:
        freeze(args, args.freeze_candidate)
    elif args.confirmation:
        confirmation(args)
    else:
        run(args)


if __name__ == "__main__":
    main()
