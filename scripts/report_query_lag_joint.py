"""Freeze the edit and the paired 6% development decision."""

import argparse
import json
from pathlib import Path

from query_body_fisher import NET_ROWS
from report_query_body_fisher import TASK_DATA, physical
from report_query_frontier import relative, save

from drydistill.eval_data import sha256
from drydistill.eval_report import read_run
from drydistill.single_probe import dump


def run(args):
    calibration = json.loads((args.artifact / "calibration.json").read_text())
    if (calibration["code_sha256"] != sha256("scripts/query_lag_joint.py")
            or calibration["plan_sha256"] != sha256(args.plan)):
        raise ValueError("Changed frozen calibration code or plan")
    plan = json.loads(args.plan.read_text())
    seed = Path(plan["seed_checkpoint"])
    if calibration["seed_mapping_sha256"] != sha256(seed / "mapping.json"):
        raise ValueError("Changed seed")
    records, comparisons = [], []
    adapter = sha256("src/drydistill/olmo_rope.py")
    candidate = None
    for task, path in TASK_DATA.items():
        target = args.input / task
        baseline, teacher = read_run(target / "teacher")
        if baseline["protocol"]["olmo_layer_rope"] != adapter or baseline["data"][task]["sha256"] != sha256(path):
            raise ValueError(f"Changed development protocol at {target}")
        scores = {"teacher": teacher[task]}
        for alias in ("cross6", "tailrankfisher512", "lagjoint512"):
            metadata, raw = read_run(target / alias)
            current = raw[task]
            if any(metadata[key] != baseline[key] for key in ("protocol", "data", "tokenizer_sha256")):
                raise ValueError(f"Protocol drift for {alias} at {target}")
            if [(r["id"], r["tokens"]) for r in current] != [(r["id"], r["tokens"]) for r in teacher[task]]:
                raise ValueError(f"Unpaired token records for {alias} at {target}")
            model = Path(metadata["checkpoint"])
            provenance = json.loads((model / "mapping.json").read_text())
            for filename in ("config.json", "mapping.json"):
                if metadata["source_hashes"][filename] != sha256(model / filename):
                    raise ValueError(f"Checkpoint drift for {alias}")
            if metadata["parameters"] != provenance["parameters"]:
                raise ValueError(f"Parameter mismatch for {alias}")
            physical(model, provenance, NET_ROWS)
            if alias == "lagjoint512":
                if model.resolve() != (args.artifact / alias).resolve():
                    raise ValueError("Unexpected candidate path")
                if provenance["score_sha256"] != sha256(args.artifact / "plane_scores.safetensors"):
                    raise ValueError("Changed mask")
                candidate = {
                    "checkpoint": str(model), "weight_sha256": provenance["model_sha256"],
                    "mapping_sha256": sha256(model / "mapping.json"),
                    "parameters": metadata["parameters"],
                }
            ppl, delta, low, high = relative(current, teacher[task])
            records.append({
                "task": task, "method": alias, "parameters": metadata["parameters"], "ppl": ppl,
                "teacher_ppl": ppl / (1 + delta / 100), "ppl_change_percent": delta,
                "ci_low_percent": low, "ci_high_percent": high,
            })
            scores[alias] = current
        for method in ("cross6", "tailrankfisher512"):
            _, delta, low, high = relative(scores["lagjoint512"], scores[method])
            comparisons.append({"task": task, "method": "lagjoint512", "reference": method,
                                "ppl_change_percent": delta, "ci_low_percent": low, "ci_high_percent": high})
    args.output.mkdir(parents=True, exist_ok=True)
    save(args.output / "development.csv", records)
    save(args.output / "paired.csv", comparisons)
    upper = {r["task"]: r["ci_high_percent"] for r in records if r["method"] == "lagjoint512"}
    dump(args.output / "development_freeze.json", {
        "seed": str(seed), "candidate": candidate, "candidate_upper_percent": upper,
        "development_gate_percent": 2, "passes_development": all(value <= 2 for value in upper.values()),
        "holdout_executed": False, "plan_sha256": calibration["plan_sha256"],
        "calibration_sha256": sha256(args.artifact / "calibration.json"),
        "paired_sha256": sha256(args.output / "paired.csv"),
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("results/query_lag_joint6"))
    parser.add_argument("--artifact", type=Path, default=Path("/tmp/dry_disutil_20261218/query_lag_joint6"))
    parser.add_argument("--output", type=Path, default=Path("reports/query_compact/lag_joint"))
    parser.add_argument("--plan", type=Path, default=Path("reports/query_compact/lag_joint/plan.json"))
    run(parser.parse_args())
