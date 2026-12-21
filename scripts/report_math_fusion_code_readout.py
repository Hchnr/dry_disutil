"""Score the code readout trial without using assessment data to fit."""

import argparse

import numpy as np

from drydistill.generation_report import bootstrap
from scripts import math_fusion_code_readout as trial
from scripts.ifeval_run import sha, write_json
from scripts.math_code_readiness import read_json
from scripts.report_math_code_channel_formal import paired

ROLES = (*trial.BASES, "protected", "unprotected")


def summary(stage, plan, scores):
    roles = ROLES if scores["feasible"] else trial.BASES
    files = [trial.generated(stage, role) for role in roles]
    raw = [{x["id"]: x for x in file["rows"]} for file in files]
    cases = plan["cohorts"][stage]
    arithmetic = [x["row"]["id"] for x in cases if x["row"]["task"] == "gsm_diag"]
    programs = [x["row"]["id"] for x in cases if x["row"]["task"] == "mbpp_diag"]
    expected = set(arithmetic + programs)
    if any(set(records) != expected or len(file["rows"]) != len(expected) for records, file in zip(raw, files, strict=True)):
        raise ValueError("Unlike fixed assessments")
    numbers = np.array([[r[i]["correct"] for i in arithmetic] for r in raw], dtype=float)
    completed = np.array([[r[i]["correct"] and r[i]["finish"] != "length" for i in arithmetic] for r in raw], dtype=float)
    code = np.array([[r[i]["correct"] for i in programs] for r in raw], dtype=float)
    stats = {m: dict(zip(roles, map(int, x.sum(1)), strict=True))
             for m, x in (("numbers", numbers), ("completed", completed), ("execution", code))}
    intervals = {}
    for name, matrix in (("numbers", numbers), ("completed", completed)):
        point, sample = bootstrap({name: matrix, "execution": code}, 10_000, 20261219)
        intervals[name] = {}
        for i, role in enumerate(roles):
            intervals[name][role] = {
                "vs_teachers": paired(point["specialty"][i] - point["specialty"][1:3].max(),
                                      sample["specialty"][i] - sample["specialty"][1:3].max(0)),
                "vs_anchor_by_metric": {m: paired(p[i] - p[0], sample[m][i] - sample[m][0]) for m, p in point.items()},
            }
    counts = {}
    for i, role in enumerate(roles):
        counts[role] = {
            "gained_code": [case for j, case in enumerate(programs) if code[i, j] > code[0, j]],
            "lost_code": [case for j, case in enumerate(programs) if code[i, j] < code[0, j]],
            "exact_arithmetic_trajectories": sum(
                raw[i][case]["generated"] == raw[0][case]["generated"] and raw[i][case]["finish"] == raw[0][case]["finish"]
                for case in arithmetic),
            "exact_code_trajectories": sum(
                raw[i][case]["generated"] == raw[0][case]["generated"] and raw[i][case]["finish"] == raw[0][case]["finish"]
                for case in programs),
        }
    admission = scores["feasible"] and (
        stats["execution"]["protected"] > stats["execution"]["anchor"]
        and stats["numbers"]["protected"] >= stats["numbers"]["anchor"]
        and stats["completed"]["protected"] >= stats["completed"]["anchor"]
        and intervals["numbers"]["protected"]["vs_teachers"]["estimate_pp"] > 0
    )
    return {"counts": stats, "math_items": len(arithmetic), "code_items": len(programs),
            "paired": intervals, "trajectory_changes": counts, "admission": admission,
            "result_sha256": {r: sha(trial.WORK / f"{stage}_{r}.json") for r in roles}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--development-only", action="store_true")
    args = parser.parse_args()
    fixed = trial.freeze()
    fit = read_json(trial.FIT)
    stages = ("development",) if args.development_only else ("development", "reserve")
    result = {"protocol_sha256": sha(trial.LOCK), "fit_sha256": sha(trial.FIT),
              "stages": {stage: summary(stage, fixed, fit) for stage in stages}}
    result["admitted"] = len(stages) == 2 and all(s["admission"] for s in result["stages"].values())
    write_json(trial.FOLDER / ("development_scores.json" if args.development_only else "scores.json"), result)
    for s, out in result["stages"].items():
        print(s, out["counts"], out["admission"], flush=True)
