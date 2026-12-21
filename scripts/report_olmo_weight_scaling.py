"""Validate physical shapes and summarize paired OLMo PPL scaling."""

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from safetensors import safe_open

from drydistill.eval_data import sha256
from drydistill.eval_report import interval, paired_ppl, read_run

TASKS = ("wiki_pg19_validation", "wiki_c4_validation")
# These reviewed revisions keep native RoPE buffers for an FFN-only width plan.
ROPE_PRESERVING_LOADERS = {
    "d1e0302fb5f2b98b287e71053c964914ad76739760c9220695d5d0ebb6cdc404",
    "e010bcabe54e3abbbe04032c962577306ded2f3d6cb28ffce585a50e9ab67918",
    "e19ff31efa63ffc736df25f022367a95cad0e307cd88c99d17c8f8c84535736c",
}


def audit_export(checkpoint, widths, parameters):
    manifest = json.loads((checkpoint / "mapping.json").read_text())
    config = json.loads((checkpoint / "config.json").read_text())
    if any(config.get(field) is not None for field in ("compact_query", "compact_key", "compact_value")):
        raise ValueError(f"Expected FFN-only compression for {checkpoint}")
    if manifest["parameters"] != parameters:
        raise ValueError(f"Incorrect parameter total for {checkpoint}")
    if any(manifest[field] != 0 for field in ("calibration_tokens", "forward_passes", "backward_steps")):
        raise ValueError(f"Unexpected construction data use for {checkpoint}")
    if config.get("intermediate_sizes", [config["intermediate_size"]] * len(widths)) != widths:
        raise ValueError(f"Incorrect declared physical widths for {checkpoint}")
    count = 0
    with safe_open(checkpoint / "model.safetensors", framework="pt", device="cpu") as model:
        for i, width in enumerate(widths):
            h = config["hidden_size"]
            for projection, shape in (("gate", [width, h]), ("up", [width, h]), ("down", [h, width])):
                key = f"model.layers.{i}.mlp.{projection}_proj.weight"
                if model.get_slice(key).get_shape() != shape:
                    raise ValueError(f"Incorrect FFN tensor shape for {checkpoint}:{key}")
        keys = model.keys()
        count = sum(math.prod(model.get_slice(key).get_shape()) for key in keys)
    if count != parameters:
        raise ValueError(f"Unexpected physical tensor total {count} for {checkpoint}")
    return manifest["model_sha256"]


def ppl(rows):
    return math.exp(sum(item["nll"] for item in rows) / sum(item["tokens"] for item in rows))


def relative(current, base):
    rng = np.random.default_rng(20261218)
    low, high = interval(paired_ppl(current, base, 10_000, rng))
    return ppl(current) / ppl(base), low, high


def verified_run(directory, task, baseline, parameters, allowed_loaders=None):
    metadata, records = read_run(directory)
    reference, teacher = baseline
    if metadata["parameters"] != parameters:
        raise ValueError(f"Unexpected strictly loaded parameter count for {directory}")
    loader = metadata.get("structure_loader", {}).get("width_search")
    if (allowed_loaders is None and loader is not None) or (allowed_loaders is not None and loader not in allowed_loaders):
        raise ValueError(f"Expected corrected structure loader for {directory}")
    for key in ("protocol", "data", "tokenizer_sha256"):
        if reference[key] != metadata[key]:
            raise ValueError(f"Different paired protocol for {directory}")
    rows = records[task]
    if [x["id"] for x in rows] != [x["id"] for x in teacher[task]]:
        raise ValueError(f"Different paired document IDs for {directory}")
    return rows, loader


def write(path, rows):
    with path.open("w", encoding="utf8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def run(args):
    plan = json.loads((args.checkpoints / "plan.json").read_text())
    base_parameters = plan["teacher_parameters"]
    width_loaders = ROPE_PRESERVING_LOADERS | {sha256("src/drydistill/width_search.py")}
    variants = [{
        "alias": "depth",
        "strategy": "prior_9216",
        "average_width": 9216,
        "layer_widths": [9216] * 32,
        "parameters": 6593368064,
        "relative_energy_dropped": [],
        "path": args.anchor,
        "results": args.results,
    }]
    for variant in plan["variants"]:
        width, strategy = variant["average_width"], variant["strategy"]
        is_variable = len(set(variant["layer_widths"])) > 1
        variants.append({
            **variant, "alias": f"{width}_{strategy}", "path": args.checkpoints / variant["name"],
            "results": args.corrected_results if is_variable else args.results,
            "allowed_loaders": width_loaders if is_variable else None,
        })
    variants.append({
        "alias": "10880_uniform",
        "strategy": "uniform_extra_bracket",
        "average_width": 10880,
        "layer_widths": [10880] * 32,
        "parameters": 7247679488,
        "relative_energy_dropped": [],
        "path": args.near_checkpoint,
        "results": args.near_results,
    })
    for v in variants:
        v["model_sha256"] = audit_export(v["path"], v["layer_widths"], v["parameters"])
    rows, thresholds, comparisons = [], defaultdict(list), []
    limit = plan["config"]["qualification"]["upper_95_limit"]
    threshold_label = {}
    for task in TASKS:
        directory = args.results / task
        baseline = read_run(directory / "teacher")
        teacher = baseline[1][task]
        records = {}
        for v in variants:
            current, loader = verified_run(
                v["results"] / task / v["alias"], task, baseline, v["parameters"], v.get("allowed_loaders")
            )
            records[v["alias"]] = current
            point, low, high = relative(current, teacher)
            state = "pass" if high <= limit else "fail" if low > limit else "inconclusive"
            thresholds[v["alias"]].append(state)
            rows.append({
                "task": task, "strategy": v["strategy"], "average_width": v["average_width"],
                "parameters": v["parameters"], "whole_model_reduction_percent": 100 * (1 - v["parameters"] / base_parameters),
                "documents": len(current), "tokens": sum(row["tokens"] for row in current),
                "teacher_ppl": ppl(teacher), "student_ppl": ppl(current),
                "ppl_increase_percent": 100 * (point - 1),
                "ci_low_percent": 100 * (low - 1), "ci_high_percent": 100 * (high - 1),
                "task_threshold": state, "model_sha256": v["model_sha256"],
                "structure_loader_sha256": loader,
            })
        for v in variants:
            if v["strategy"] in ("protected", "relative"):
                uniform = records[f"{v['average_width']}_uniform"]
                point, low, high = relative(records[v["alias"]], uniform)
                comparisons.append({
                    "task": task, "strategy": v["strategy"], "average_width": v["average_width"],
                    "delta_vs_uniform_percent": 100 * (point - 1),
                    "ci_low_percent": 100 * (low - 1), "ci_high_percent": 100 * (high - 1),
                })
    for v in variants:
        states = thresholds[v["alias"]]
        state = "fail" if "fail" in states else "pass" if all(x == "pass" for x in states) else "inconclusive"
        threshold_label[v["alias"]] = state
    args.output.mkdir(parents=True, exist_ok=True)
    write(args.output / "scaling_development.csv", rows)
    write(args.output / "scaling_allocation_contrasts.csv", comparisons)
    write(args.output / "scaling_allocations.csv", [
        {"strategy": v["strategy"], "average_width": v["average_width"], "layer": index + 1,
         "physical_width": width, "parameters": v["parameters"], "joint_threshold": threshold_label[v["alias"]],
         "relative_energy_dropped": v["relative_energy_dropped"][index] if v["relative_energy_dropped"] else None}
        for v in variants for index, width in enumerate(v["layer_widths"])
    ])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", type=Path, default=Path("artifacts/weight_moments_scaling"))
    parser.add_argument("--anchor", type=Path, default=Path("artifacts/weight_moments_olmo/olmo-base_9216_depth"))
    parser.add_argument("--results", type=Path, default=Path("results/weight_moments_scaling"))
    parser.add_argument("--corrected-results", type=Path, default=Path("results/weight_moments_scaling_corrected"))
    parser.add_argument("--near-checkpoint", type=Path, default=Path("artifacts/weight_moments_scaling_near/olmo-base_10880_depth"))
    parser.add_argument("--near-results", type=Path, default=Path("results/weight_moments_scaling_near"))
    parser.add_argument("--output", type=Path, default=Path("reports/weight_moments"))
    run(parser.parse_args())


if __name__ == "__main__":
    main()
