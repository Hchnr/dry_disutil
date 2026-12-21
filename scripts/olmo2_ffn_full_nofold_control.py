"""Reuse the frozen full-covariance mask and isolate folding from propagation."""

import argparse
import json
from hashlib import file_digest
from pathlib import Path

from olmo2_ffn_diagonal_propagation import study
from olmo2_ffn_gaussian_fold import apply_layer
from query_layered_frontier import write_student
from report_query_frontier import relative, save

from drydistill.eval_data import sha256
from drydistill.eval_report import read_run
from drydistill.query_compact import read_weights
from drydistill.single_probe import dump


def export(path, control):
    reference = json.loads(Path(control["reference_study"]).read_text())
    folder = Path(reference["candidate"])
    if sha256(folder / "mapping.json") != control["reference_mapping_sha256"]:
        raise ValueError("Changed full-covariance reference mask")
    original = json.loads((folder / "mapping.json").read_text())
    base, output = (Path(control[key]) for key in ("base", "candidate"))
    if output.exists():
        raise ValueError("Use a fresh checkpoint path")
    with (base / "model.safetensors").open("rb") as weights:
        if file_digest(weights, "sha256").hexdigest() != original["base_model_sha256"]:
            raise ValueError("Changed physical source weights")
    config = json.loads((base / "config.json").read_text())
    config["intermediate_size"] = control["width"]
    weights = read_weights(base)
    for i, layer in enumerate(original["layers"]):
        if layer["layer"] != i + 1 or len(set(layer["removed"])) != control["removed_per_layer"]:
            raise ValueError("Changed frozen per-layer mask")
        apply_layer(weights, i, {"removed": layer["removed"], "folds": []})
    count = sum(value.numel() for value in weights.values())
    if count != control["parameters"]:
        raise ValueError("Unexpected parameter count")
    digest = write_student(weights, config, base, output)
    dump(output / "mapping.json", {
        "mode": "bounded_axes_ffn_full_nofold", "parameters": count,
        "original_parameters": control["teacher_parameters"], "model_sha256": digest,
        "base_model_sha256": original["base_model_sha256"], "plan_sha256": sha256(path),
        "reference_mapping_sha256": control["reference_mapping_sha256"],
        "calibration_tokens": 0, "forward_passes": 0, "backward_steps": 0,
        "layers": [{"layer": row["layer"], "removed": row["removed"]} for row in original["layers"]],
    })
    print(f"{output.name}: {count} parameters, sha256={digest}", flush=True)


def compare(path, control):
    full = json.loads(Path(control["reference_study"]).read_text())
    marginal = json.loads(Path(control["diagonal_study"]).read_text())
    labels = ("folded_full", "plain_full", "plain_diagonal")
    plans = dict(zip(labels, (full, control, marginal), strict=True))
    estimates = []
    for task in control["development"]:
        records = {}
        protocol = None
        for label, plan in plans.items():
            directory = Path(plan["results"]) / task / Path(plan["candidate"]).name
            meta, data = read_run(directory)
            if meta["parameters"] != control["parameters"]:
                raise ValueError("Unmatched budget")
            shared = [meta[name] for name in ("data", "protocol", "tokenizer_sha256")]
            if protocol is not None and protocol != shared:
                raise ValueError(f"Unmatched evaluation at {directory}")
            protocol = shared
            records[label] = data[task]
        for actual, baseline in (("plain_full", "folded_full"), ("plain_diagonal", "plain_full")):
            a, b = records[actual], records[baseline]
            if [(row["id"], row["tokens"]) for row in a] != [(row["id"], row["tokens"]) for row in b]:
                raise ValueError(f"Unpaired inputs for {task}")
            ppl, delta, lower, upper = relative(a, b)
            estimates.append({"task": task, "model": actual, "reference": baseline, "ppl": ppl,
                              "change_percent": delta, "lower": lower, "upper": upper})
    save(path.parent / "causal_paired.csv", estimates)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("step", choices=("export", "compare"))
    args = parser.parse_args()
    control = study(args.plan)
    (export if args.step == "export" else compare)(args.plan, control)
