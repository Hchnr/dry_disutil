"""Audit pooled Q/K calibration scores and paired development outcomes."""

import argparse
import json
import math
from pathlib import Path

import torch
from query_body_fisher import NET_ROWS
from report_query_body_fisher import TASK_DATA, physical
from report_query_frontier import relative, save
from safetensors.torch import load_file
from scipy.stats import spearmanr

from drydistill.eval_data import sha256
from drydistill.eval_report import read_run
from drydistill.single_probe import dump

BASELINES = ("cross6", "fisher512", "exact512")
POOLS = ("4x128", "2x256")
METHODS = ("fisher", "exact")
STUDENTS = tuple(method + pool for pool in POOLS for method in METHODS)
CONTROLS = ("fisherhistory512", "fisherreset512")


def calibration_diagnostics(root, output):
    original = load_file(root / "query_body_fisher_finite/plane_scores.safetensors")
    masses, correlations = [], []
    for pool in POOLS:
        path = root / ("query_body_pool_" + pool)
        calibration = json.loads((path / "calibration.json").read_text())
        observed = load_file(path / "scores_per_document.safetensors")
        pooled = load_file(path / "plane_scores.safetensors")
        allowed = (~observed["base"]).any(dim=(1, 3))
        documents = [doc["id"] for doc in calibration["documents"]]
        if calibration["teacher_forward_tokens"] != 512 or calibration["teacher_forwards"] != 1:
            raise ValueError(f"Invalid scoring budget for {pool}")
        for name in METHODS:
            if not torch.equal(observed[name].mean(0), pooled[name + "pool512"]) or observed[name].shape[0] != len(documents):
                raise ValueError(f"Incorrect arithmetic pooling for {pool}/{name}")
            doc_cost = observed[name][:, allowed]
            total = doc_cost.sum()
            for doc, values in zip(documents, doc_cost, strict=True):
                masses.append({
                    "pool": pool, "objective": name, "document": doc, "total": float(values.sum()),
                    "share_of_aggregate_mass": float(values.sum() / total),
                    "fraction_zero": float((values == 0).double().mean()),
                    "spearman_vs_orig_single512": float(spearmanr(values.numpy(), original[name + "512"][allowed].numpy()).statistic),
                })
            for i, a in enumerate(documents):
                for j, b in enumerate(documents[i + 1:], i + 1):
                    correlations.append({
                        "pool": pool, "objective": name, "first_doc": a, "second_doc": b,
                        "spearman": float(spearmanr(doc_cost[i].numpy(), doc_cost[j].numpy()).statistic),
                    })
    save(output / "document_score_mass.csv", masses)
    save(output / "document_score_correlations.csv", correlations)


def audited_score(where, name, task, standard, truth):
    meta, records = read_run(where / name)
    current = records[task]
    if any(meta[key] != standard[key] for key in ("protocol", "data", "tokenizer_sha256")):
        raise ValueError(f"Scoring protocol differs for {task}/{name}")
    if [(r["id"], r["tokens"]) for r in current] != [(r["id"], r["tokens"]) for r in truth]:
        raise ValueError(f"Unpaired documents for {task}/{name}")
    checkpoint = Path(meta["checkpoint"])
    manifest_path = checkpoint / "mapping.json"
    manifest = json.loads(manifest_path.read_text())
    if any(meta["source_hashes"][f] != sha256(checkpoint / f) for f in ("config.json", "mapping.json")):
        raise ValueError(f"Changed checkpoint for {task}/{name}")
    if meta["parameters"] != manifest["parameters"]:
        raise ValueError(f"Loaded parameter count changed for {task}/{name}")
    physical(checkpoint, manifest, NET_ROWS)
    if name in (*STUDENTS, *CONTROLS):
        calibration = manifest["calibration"]
        if calibration["plan_sha256"] != sha256(calibration["plan"]):
            raise ValueError("Calibration plan changed")
        if (manifest["calibration_tokens"], manifest["forward_passes"], manifest["backward_steps"]) != (512, 1, 0):
            raise ValueError("Invalid pooled calibration budget")
        if manifest["score_sha256"] != sha256(checkpoint.parent / "plane_scores.safetensors"):
            raise ValueError(f"Frozen plane scores changed for {name}")
    return current, manifest, checkpoint


def history_diagnostic(path, output):
    summaries, contrasts = [], []
    for task in TASK_DATA:
        where = path / task
        standard, data = read_run(where / "teacher")
        docs = data[task]
        known = {"teacher": docs}
        for name in ("fisher512", "fisher4x128", *CONTROLS):
            rows, mapping, checkpoint = audited_score(where, name, task, standard, docs)
            known[name] = rows
            value, delta, lo, hi = relative(rows, docs)
            summaries.append({
                "task": task, "name": name, "parameters": mapping["parameters"], "ppl": value,
                "ppl_change_percent": delta, "ci_low_percent": lo, "ci_high_percent": hi,
                "checkpoint": str(checkpoint), "mapping_sha256": sha256(checkpoint / "mapping.json"),
                "model_sha256": mapping["model_sha256"],
            })
        for probe, reference in (("fisherhistory512", "fisher512"), ("fisherhistory512", "fisherreset512"),
                                 ("fisherreset512", "fisher4x128")):
            _, delta, lo, hi = relative(known[probe], known[reference])
            contrasts.append({"task": task, "student": probe, "baseline": reference, "ppl_change_percent": delta,
                              "ci_low_percent": lo, "ci_high_percent": hi})
    save(output / "history_control.csv", summaries)
    save(output / "history_control_paired.csv", contrasts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=Path("results/query_body_pool"))
    parser.add_argument("--artifacts", type=Path, default=Path("/tmp/dry_disutil_20261218"))
    parser.add_argument("--output", type=Path, default=Path("reports/query_compact/body_pool"))
    parser.add_argument("--history", type=Path)
    parser.add_argument("--freeze", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    development, paired, checkpoints = [], [], {}
    phase_hash = sha256("src/drydistill/olmo_rope.py")
    for task, input_path in TASK_DATA.items():
        where = args.raw / task
        teacher_meta, sources = read_run(where / "teacher")
        if (teacher_meta["protocol"]["olmo_layer_rope"] != phase_hash
                or teacher_meta["data"][task]["sha256"] != sha256(input_path)):
            raise ValueError("Development scores differ from the frozen protocol")
        truth = sources[task]
        observations = {}
        for name in (*BASELINES, *STUDENTS):
            if not (where / name / "collected.json").exists():
                continue
            rows, manifest, checkpoint = audited_score(where, name, task, teacher_meta, truth)
            observations[name] = rows
            ppl, delta, lo, hi = relative(rows, truth)
            development.append({
                "task": task, "student": name, "parameters": manifest["parameters"], "documents": len(rows),
                "calibration_tokens": manifest["calibration_tokens"], "ppl": ppl,
                "teacher_ppl": math.exp(sum(row["nll"] for row in truth) / sum(row["tokens"] for row in truth)),
                "ppl_change_percent": delta, "ci_low_percent": lo, "ci_high_percent": hi,
                "weight_sha256": manifest["model_sha256"],
            })
            checkpoints[name] = {"checkpoint": str(checkpoint), "mapping_sha256": sha256(checkpoint / "mapping.json"),
                                 "model_sha256": manifest["model_sha256"]}
        for name, rows in observations.items():
            if name not in STUDENTS:
                continue
            for baseline in BASELINES:
                if baseline != "cross6" and not name.startswith(baseline.removesuffix("512")):
                    continue
                if baseline not in observations:
                    continue
                _, delta, lo, hi = relative(rows, observations[baseline])
                paired.append({"task": task, "student": name, "baseline": baseline,
                               "ppl_change_percent": delta, "ci_low_percent": lo, "ci_high_percent": hi})
    save(args.output / "development.csv", development)
    if paired:
        save(args.output / "paired.csv", paired)
    if all((args.artifacts / ("query_body_pool_" + pool) / "scores_per_document.safetensors").exists() for pool in POOLS):
        calibration_diagnostics(args.artifacts, args.output)
    if args.history:
        history_diagnostic(args.history, args.output)
    if args.freeze:
        if len(development) != len(TASK_DATA) * (len(BASELINES) + len(STUDENTS)):
            raise ValueError("Both development corpora must finish before the gate")
        worst = {name: max(r["ci_high_percent"] for r in development if r["student"] == name) for name in STUDENTS}
        passing = sorted(name for name in STUDENTS if worst[name] <= 2.0)
        dump(args.output / "development_freeze.json", {
            "decision": "Both document-paired 95% interval upper bounds must be <= 2%",
            "passing": passing, "selected": min(passing, key=lambda n: (worst[n], n), default=None),
            "worst_upper_percent": worst, "checkpoints": checkpoints, "adapter_sha256": phase_hash,
            "development_sha256": sha256(args.output / "development.csv"),
            "calibration_plan_sha256": sha256(args.output / "calibration_plan.json"),
        })


if __name__ == "__main__":
    main()
