"""Summarize the frozen channel candidate's full original formal evaluation."""

from pathlib import Path
from statistics import median

import numpy as np

from drydistill.generation import load_rows
from drydistill.generation_report import bootstrap
from scripts import math_code_channel_formal as experiment
from scripts.ifeval_run import REPORTS, sha, write_json
from scripts.math_code_readiness import read_json
from scripts.math_natural_finalization import events

SCORES = REPORTS / "math_code_channel_formal_scores.json"


def paired(point, trials):
    return {"estimate_pp": float(point), "paired_95_pp": np.quantile(trials, [0.025, 0.975]).tolist()}


def summaries(samples, reference):
    g = samples["gsm8k"]
    c = samples["humaneval"]
    explicit = [
        bool(
            r["correct"]
            and any(e["category"] == "explicit_final" for e in events(r["text"], reference[r["id"]]))
        )
        for r in g
    ]
    return {
        "gsm8k": [r["correct"] for r in g],
        "humaneval": [r["correct"] for r in c],
        "gsm8k_explicit_final_correct": explicit,
        "gsm8k_standard_marker_correct": [bool(r["correct"] and r["has_marker"]) for r in g],
        "gsm8k_completed_numeric": [bool(r["correct"] and r["finish"] != "length") for r in g],
        "gsm8k_normal_stop": [r["finish"] != "length" for r in g],
        "humaneval_normal_stop": [r["finish"] != "length" for r in c],
    }


def main():
    cfg = read_json(experiment.PLAN)
    locked = experiment.freeze(cfg)
    models = ["olmo-code", "olmo-math31", cfg["candidate"]]
    tasks = locked["expected_ids"]
    per_model, receipts = {}, {}
    for name in models:
        path = experiment.OUTPUTS / name
        rows, done = experiment.validate_rows(path, cfg, name, tasks, locked["common_settings"])
        lookup = {(r["task"], r["id"]): r for r in rows}
        per_model[name] = {t: [lookup[t, item] for item in ids] for t, ids in tasks.items()}
        receipts[name] = {
            "formal_output_sha256": sha(path / "formal.jsonl"),
            "formal_config_sha256": sha(path / "formal.config.json"),
            "formal_done_sha256": sha(path / "formal.done.json"),
            "parameters": done["parameters"],
            "device": done["device"],
            "verification": done["verification"],
            "decode_seconds": done["decode_seconds"],
            "wall_seconds": done["wall_seconds"],
        }
        print(
            name,
            "absolute scores",
            {t: sum(r["correct"] for r in records) for t, records in per_model[name].items()},
            flush=True,
        )
    labels = {r["id"]: r["answer"] for r in load_rows("gsm8k")}
    indicators = {name: summaries(records, labels) for name, records in per_model.items()}
    arrays = {
        metric: np.asarray([indicators[n][metric] for n in models], dtype=np.float64)
        for metric in indicators[models[0]]
    }
    main_metrics = ["gsm8k", "humaneval"]
    seed, reps = locked["bootstrap_seed"], locked["bootstrap_reps"]
    means, draws = bootstrap({name: arrays[name] for name in main_metrics}, reps, seed)
    primary = {}
    for metric, values in means.items():
        current = {
            "percentage": dict(zip(models, values.tolist(), strict=True)),
            "candidate_vs_each": {
                name: paired(values[2] - values[i], draws[metric][2] - draws[metric][i])
                for i, name in enumerate(models[:2])
            },
        }
        if metric == "specialty":
            current["candidate_vs_max_teacher"] = paired(
                values[2] - values[:2].max(), draws[metric][2] - draws[metric][:2].max(axis=0)
            )
        else:
            current["counts"] = {name: int(x.sum()) for name, x in zip(models, arrays[metric], strict=True)}
            current["candidate_discordance"] = {
                name: {
                    "candidate_only": int(np.sum((arrays[metric][2] == 1) & (arrays[metric][i] == 0))),
                    "teacher_only": int(np.sum((arrays[metric][i] == 1) & (arrays[metric][2] == 0))),
                }
                for i, name in enumerate(models[:2])
            }
        primary[metric] = current
    supplemental = {}
    for metric, values in arrays.items():
        if metric in main_metrics:
            continue
        point, boot = bootstrap({metric: values}, reps, seed)
        supplemental[metric] = {
            "counts": {name: int(x.sum()) for name, x in zip(models, values, strict=True)},
            "candidate_vs_each": {
                name: paired(point[metric][2] - point[metric][i], boot[metric][2] - boot[metric][i])
                for i, name in enumerate(models[:2])
            },
        }
    overlap = {}
    for task in main_metrics:
        code, math, student = arrays[task].astype(bool)
        groups = {
            "both_teachers": code & math,
            "code_only": code & ~math,
            "math_only": math & ~code,
            "neither_teacher": ~(code | math),
        }
        overlap[task] = {
            k: {"questions": int(mask.sum()), "candidate_correct": int((mask & student).sum())}
            for k, mask in groups.items()
        }
    lengths = {
        name: {
            task: {
                "median": median(r["tokens"] for r in rs),
                "mean": sum(r["tokens"] for r in rs) / len(rs),
                "length_limit": sum(r["finish"] == "length" for r in rs),
            }
            for task, rs in records.items()
        }
        for name, records in per_model.items()
    }
    score = {
        "formal_lock_sha256": sha(experiment.LOCK),
        "primary": primary,
        "supplemental": supplemental,
        "teacher_overlap_by_original_task": overlap,
        "lengths": lengths,
        "run_provenance": receipts,
        "original_code_cache": str(Path(cfg["code_layered_formal_cache"])),
    }
    write_json(SCORES, score)
    print(score, flush=True)


if __name__ == "__main__":
    main()
