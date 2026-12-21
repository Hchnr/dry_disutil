"""Audit paired development scores and write the weight-moment report tables."""

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean

import numpy as np

from drydistill.eval_report import interval, paired_accuracy, paired_ppl, read_run

FAMILIES = {"qwen": 444487552, "smollm2-360m": 326431680}
TASKS = ("wiki_validation", "wiki_pg19_validation", "arc_challenge_validation")
RUNS = {
    "weight_moments": {
        "teacher": "teacher",
        "norm": "norm",
        "local": "local",
        "diagonal": "diagonal",
        "depth": "depth",
        "activation1": "activation512",
        "blend1": "blend512",
        "activation4": "activation2048",
    },
    "weight_moments_32": {
        "activation1": "activation32",
        "blend1": "blend32",
        "guarded1": "guarded32",
    },
    "weight_moments_references": {
        "folding": "folding",
        "lila_sensitivity": "lila_sensitivity",
        "weight_pair": "weight_pair",
    },
    "weight_moments_self": {"single_position": "single_position"},
}
CONTRASTS = (
    ("depth", "teacher"),
    ("depth", "norm"),
    ("depth", "local"),
    ("depth", "diagonal"),
    ("depth", "weight_pair"),
    ("depth", "lila_sensitivity"),
    ("depth", "folding"),
    ("depth", "activation2048"),
    ("single_position", "depth"),
    ("single_position", "folding"),
    ("single_position", "teacher"),
    ("blend512", "activation512"),
    ("blend32", "activation32"),
    ("guarded32", "activation32"),
)


def write_csv(path, rows):
    with path.open("w", encoding="utf8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def compare(task, student, reference):
    rng = np.random.default_rng(20261218)
    if task.startswith("wiki"):
        loss = sum(a["nll"] - b["nll"] for a, b in zip(student, reference, strict=True))
        delta = 100 * math.expm1(loss / sum(row["tokens"] for row in student))
        lower, upper = interval(100 * (paired_ppl(student, reference, 10_000, rng) - 1))
    else:
        a = [row["correct"] for row in student]
        b = [row["correct"] for row in reference]
        delta = 100 * (mean(a) - mean(b))
        lower, upper = interval(paired_accuracy(a, b, 10_000, rng))
    return {"delta": delta, "ci_low": lower, "ci_high": upper}


def load_records(root, model, task):
    records = {}
    protocol = None
    for directory, aliases in RUNS.items():
        for alias, label in aliases.items():
            folder = root / directory / f"{model}_{task}" / alias
            meta, raw = read_run(folder)
            rows = raw[task]
            ids = [row["id"] for row in rows]
            binding = [meta[k] for k in ("protocol", "tokenizer_sha256", "data")] + [ids]
            if protocol is None:
                protocol = binding
            if protocol != binding:
                raise ValueError(f"Unpaired score files at {folder}")
            if alias != "teacher" and meta["parameters"] != FAMILIES[model]:
                raise ValueError(f"Unexpected deployed parameter count at {folder}")
            records[label] = (meta["parameters"], rows)
    return records


def development(root):
    scores, contrasts = [], []
    for model in FAMILIES:
        for task in TASKS:
            records = load_records(root, model, task)
            ppl = task.startswith("wiki")
            unit = "relative_ppl_percent" if ppl else "accuracy_percentage_points"
            for method, (parameters, rows) in records.items():
                if ppl:
                    tokens = sum(r["tokens"] for r in rows)
                    score = math.exp(sum(r["nll"] for r in rows) / tokens)
                else:
                    score = 100 * mean(r["correct"] for r in rows)
                scores.append({
                    "model": model, "task": task, "method": method, "parameters": parameters,
                    "items": len(rows), "metric": "ppl" if ppl else "accuracy_percent", "score": score,
                })
            for method, base in CONTRASTS:
                result = compare(task, records[method][1], records[base][1])
                contrasts.append({"model": model, "task": task, "method": method, "reference": base,
                                  "delta_unit": unit, **result})
    return scores, contrasts


def mechanism(root):
    rows, cost = [], []
    for model in FAMILIES:
        for directory, name in (
            ("weight_moments", "main"), ("weight_moments_32", "32_tokens"),
            ("weight_moments_self", "single_position"),
        ):
            source = root / directory / f"{model}.json"
            report = json.loads(source.read_text())
            draws = report["layers"]
            n = len(draws)
            strata = [("all", draws), *((str(k + 1), draws[k * n // 3:(k + 1) * n // 3]) for k in range(3))]
            for depth, layers in strata:
                for method in layers[0]["validation"]:
                    for stratum in ("all", "prefix", "body"):
                        values = [row["validation"][method][stratum] for row in layers]
                        rows.append({
                            "model": model, "run": name, "depth_third": depth, "layers": len(layers),
                            "method": method, "position": stratum,
                            **{metric: mean(row[metric] for row in values) for metric in values[0]},
                        })
            for checkpoint in report["exports"]:
                cost.append({
                    "model": model, "run": name, "method": checkpoint["name"],
                    "parameters": checkpoint["parameters"],
                    "calibration_tokens": checkpoint["calibration_tokens"],
                    "forwards": checkpoint["forward_passes"],
                    "backwards": checkpoint["backward_steps"],
                    "calibration_sha256": checkpoint["calibration_raw_sha256"],
                    "model_sha256": checkpoint["model_sha256"],
                    "weight_construction_seconds": report["weight_construction_seconds"],
                    "weight_peak_allocated_gib": report["weight_peak_allocated_bytes"] / 2**30,
                    "validation_calibration_sha256": report["validation"]["sha256"],
                })
    return rows, cost


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--output", type=Path, default=Path("reports/weight_moments"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    scores, contrasts = development(args.results)
    diagnostics, cost = mechanism(args.results)
    for name, rows in (("development", scores), ("contrasts", contrasts), ("mechanism", diagnostics), ("cost", cost)):
        write_csv(args.output / f"{name}.csv", rows)


if __name__ == "__main__":
    main()
