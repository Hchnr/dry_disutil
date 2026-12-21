"""Audit and report the three fixed-budget end-to-end output-KL swaps."""

import argparse
import json
from pathlib import Path
from statistics import median

import torch
from query_body_fisher import NET_ROWS
from query_output_kl_swaps import exchanges
from report_query_body_fisher import TASK_DATA, physical
from report_query_frontier import relative, save
from safetensors.torch import load_file

from drydistill.eval_data import sha256
from drydistill.eval_report import read_run
from drydistill.single_probe import dump

BASELINES = ("cross6", "tailrankfisher512")
STUDIES = {
    "query_output_kl_swaps": ("swapmean512", "swaprisk512"),
    "query_output_kl_guard": ("swapguard512",),
}
TEACHER_TRAIN_DOC = "86ad800d071020e8086da4471ebc0db30bd0066a9730958389784d1b016dc6db"


def checked_result(run, alias, task, teacher, original):
    metadata, result = read_run(run / alias)
    rows = result[task]
    for key in ("protocol", "data", "tokenizer_sha256"):
        if metadata[key] != teacher[key]:
            raise ValueError(f"Compared runs have different {key}: {run}/{alias}")
    if [(r["id"], r["tokens"]) for r in rows] != [(r["id"], r["tokens"]) for r in original]:
        raise ValueError(f"Scores do not match the frozen document set: {run}/{alias}")
    return metadata, rows


def checked_model(metadata, path):
    if Path(metadata["checkpoint"]).resolve() != path.resolve():
        raise ValueError(f"Wrong checkpoint path for {path}")
    for name in ("config.json", "mapping.json"):
        if metadata["source_hashes"][name] != sha256(path / name):
            raise ValueError(f"Changed checkpoint metadata for {path}")
    mapping = json.loads((path / "mapping.json").read_text())
    if mapping["parameters"] != metadata["parameters"]:
        raise ValueError(f"Physical and loaded parameter counts differ for {path}")
    physical(path, mapping, NET_ROWS)
    return mapping


def calibration_rows(probe, guard):
    trials = probe["trials"]
    anchor = trials["anchor"]
    values = []
    for mode in ("mean", "risk"):
        seed_objective = anchor["mean_kl"]
        if mode == "risk":
            seed_objective = 0.5 * (anchor["mean_kl"] + anchor["worst_quartile_kl"])
        for count in probe["line_search_swaps"]:
            result = trials[f"{mode}_{count}"]
            chosen = trials[f"swap{mode}512"]["exchange_pairs"] == count
            measured = result["mean_kl"]
            if mode == "risk":
                measured = 0.5 * (result["mean_kl"] + result["worst_quartile_kl"])
            values.append({
                "objective": mode, "proposed_exchanges": count, "exported": chosen,
                "anchor_objective": seed_objective, "predicted_reduction": result["linear_kl_reduction"],
                "replayed_objective": measured, "replayed_objective_change": measured - seed_objective,
                "replayed_mean_kl": result["mean_kl"], "replayed_worst_quartile_mean_kl": result["worst_quartile_kl"],
            })
    groups = []
    for i, group in enumerate(("even", "odd")):
        seed = guard["anchor_cost_by_query_group"][i]
        chosen = guard["chosen_cost_by_query_group"][i]
        groups.append({
            "query_group": group, "number_of_queries": guard["scored_queries"] // 2,
            "accepted_exchanges": guard["chosen_exchanges"], "anchor_objective": seed,
            "replayed_objective": chosen, "replayed_reduction_percent": 100 * (1 - chosen / seed),
        })
    return values, groups


def priority_diagnostics(paths, calibrations, priority_path):
    probe_key, guard_key = STUDIES
    gradients = load_file(paths[probe_key] / "plane_scores.safetensors")
    guard = load_file(paths[guard_key] / "plane_scores.safetensors")
    priority = load_file(priority_path)["tailrankfisher512"]
    flat = priority.flatten()
    anchor = gradients["anchor"]
    if not torch.equal(guard["anchor"], anchor):
        raise ValueError("Exact replay used a different seed mask")
    rows = []
    for mode in ("mean", "risk"):
        alias = f"swap{mode}512"
        count = calibrations[probe_key]["trials"][alias]["exchange_pairs"]
        snapshots, moves = exchanges(anchor, gradients["base"], priority, gradients[mode], (count,))
        if not torch.equal(snapshots[count], ~gradients[alias].bool()):
            raise ValueError(f"Reconstructed swaps do not match the archived {alias} mask")
        ratios = [float(flat[remove] / flat[restore]) for restore, remove, _ in moves]
        rows.append({
            "candidate": alias, "exchanges": count, "median_deleted_over_restored_priority": median(ratios),
            "maximum_deleted_over_restored_priority": max(ratios),
        })
    rows.append({
        "candidate": "swapguard512", "exchanges": calibrations[guard_key]["chosen_exchanges"],
        "median_deleted_over_restored_priority": "", "maximum_deleted_over_restored_priority": "",
    })
    for row in rows:
        cache = guard if row["candidate"] == "swapguard512" else gradients
        mask = ~cache[row["candidate"]].bool()
        deleted, restored = mask & ~anchor, anchor & ~mask
        if int(deleted.sum()) != row["exchanges"] or int(restored.sum()) != row["exchanges"]:
            raise ValueError("Masks do not perform the recorded number of exchanges")
        row.update({
            "total_deleted_priority": float(priority[deleted].sum()),
            "total_restored_priority": float(priority[restored].sum()),
        })
    return rows


def run(args):
    anchor = "tailrankfisher512"
    probe_key, guard_key = STUDIES
    paths = {k: args.artifacts / k for k in STUDIES}
    calibrations = {k: json.loads((p / "calibration.json").read_text()) for k, p in paths.items()}
    for key, meta in calibrations.items():
        if (meta["doc_id"] != "train-0000" or meta["teacher_forward_tokens"] != 512
                or meta["token_ids_sha256"]["512"] != TEACHER_TRAIN_DOC
                or meta["dataset_sha256"] != sha256(meta["dataset"])):
            raise ValueError(f"Unexpected calibration input for {key}")
    if calibrations[guard_key]["proposal_score_sha256"] != sha256(paths[probe_key] / "plane_scores.safetensors"):
        raise ValueError("The exact replay came from a different gradient search")
    phase_hash = sha256("src/drydistill/olmo_rope.py")
    development, paired, checkpoints = [], [], {}
    for task, input_path in TASK_DATA.items():
        baseline = args.input / probe_key / task
        teacher, observed = read_run(baseline / "teacher")
        truth = observed[task]
        if teacher["protocol"]["olmo_layer_rope"] != phase_hash or teacher["data"][task]["sha256"] != sha256(input_path):
            raise ValueError(f"Changed frozen development protocol for {task}")
        records = {}
        for alias in BASELINES:
            metadata, records[alias] = checked_result(baseline, alias, task, teacher, truth)
            mapping = checked_model(metadata, Path(metadata["checkpoint"]))
            if alias == anchor and any(m["anchor_model_sha256"] != mapping["model_sha256"] for m in calibrations.values()):
                raise ValueError(f"The calibrated anchor differs from the scored anchor for {task}")
        for kind, aliases in STUDIES.items():
            study = args.input / kind / task
            for baseline_name, original in (("teacher", truth), *((name, records[name]) for name in BASELINES)):
                _, replayed = checked_result(study, baseline_name, task, teacher, truth)
                if replayed != original:
                    raise ValueError(f"Copied baseline differs in {study}/{baseline_name}")
            for alias in aliases:
                metadata, records[alias] = checked_result(study, alias, task, teacher, truth)
                path = paths[kind] / alias
                mapping = checked_model(metadata, path)
                if (mapping["calibration"] != calibrations[kind] or mapping["calibration_tokens"] != 512
                        or mapping["backward_steps"] != 2 or mapping["optimizer_steps"] != 0
                        or mapping["score_sha256"] != sha256(paths[kind] / "plane_scores.safetensors")):
                    raise ValueError(f"Unexpected construction provenance for {path}")
                checkpoints[alias] = {
                    "checkpoint": str(path), "mapping_sha256": sha256(path / "mapping.json"),
                    "model_sha256": mapping["model_sha256"], "physical_parameters": mapping["parameters"],
                    "unique_calibration_tokens": mapping["calibration_tokens"],
                    "construction_forward_calls": mapping["forward_passes"], "backward_calls": mapping["backward_steps"],
                }
        for alias, rows in records.items():
            ppl, change, low, high = relative(rows, truth)
            development.append({
                "task": task, "candidate": alias, "parameters": 6860128256, "documents": len(rows), "ppl": ppl,
                "teacher_ppl": ppl / (1 + change / 100), "ppl_change_percent": change,
                "ci_low_percent": low, "ci_high_percent": high,
            })
            if alias not in BASELINES:
                for reference in BASELINES:
                    _, change, low, high = relative(rows, records[reference])
                    paired.append({
                        "task": task, "candidate": alias, "reference": reference, "documents": len(rows),
                        "ppl_change_percent": change, "ci_low_percent": low, "ci_high_percent": high,
                    })
    args.output.mkdir(parents=True, exist_ok=True)
    save(args.output / "development.csv", development)
    save(args.output / "paired.csv", paired)
    trials, groups = calibration_rows(calibrations[probe_key], calibrations[guard_key])
    save(args.output / "calibration_trials.csv", trials)
    save(args.output / "calibration_guard.csv", groups)
    save(args.output / "priority_drift.csv", priority_diagnostics(paths, calibrations, args.anchor_scores))
    maxima = {name: max(r["ci_high_percent"] for r in development if r["candidate"] == name) for name in checkpoints}
    dump(args.output / "development_decision.json", {
        "criterion": "Both 95% paired interval upper bounds must be <= 2% versus the teacher",
        "split_scope": "PG-19 development and first C4 development shard",
        "evaluated_independent_holdout": False,
        "candidates_passing_development": [name for name in checkpoints if maxima[name] <= 2.0],
        "worst_interval_upper_percent": maxima, "checkpoints": checkpoints,
        "development_sha256": sha256(args.output / "development.csv"),
        "paired_sha256": sha256(args.output / "paired.csv"),
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("results"))
    parser.add_argument("--artifacts", type=Path, default=Path("/tmp/dry_disutil_20261218"))
    parser.add_argument("--anchor-scores", type=Path,
                        default=Path("/tmp/dry_disutil_20261218/query_calibration_context/plane_scores.safetensors"))
    parser.add_argument("--output", type=Path, default=Path("reports/query_compact/output_kl_swaps"))
    run(parser.parse_args())
