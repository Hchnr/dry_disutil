"""Compare layer-RoPE candidates on the frozen diagnostic split and apply its gate."""

import json
import math
from contextlib import chdir
from pathlib import Path

import numpy as np

from drydistill.generation_report import read_scores
from scripts.ifeval_anchor_layer_rope import (
    ARTIFACTS,
    DECISION,
    PLAN,
    ROOT,
    ROPE_LOCK,
    aliases,
    pinned_runner,
    verify_lock,
)
from scripts.ifeval_compare import read
from scripts.ifeval_fusion_scores import item_report
from scripts.ifeval_layer_rope import ROPE_SOURCES, read_json
from scripts.ifeval_run import DIRECT_CONFIG, REPORTS, sha, write_json, write_table

STEM = "ifeval_anchor_layer_rope"
GEN = Path("results/generation")


def model_hash(name, sources):
    if name in sources:
        return sources[name]["manifest_sha256"]
    return sha(ARTIFACTS / name / "fusion.json")


def read_diagnostic(plan, lock):
    names = [*aliases(plan), *plan["candidates"]]
    decoder_sha = read_json(ROPE_LOCK)["position_source_sha256"][str(ROPE_SOURCES[0])]
    sources = lock["sources"]
    with chdir(ROOT):
        coding, _ = read_scores(GEN, names, "diag")
        for name in names:
            meta = read_json(GEN / name / "diag.config.json")
            if meta["scorer_hashes"]["olmo_decode.py"] != decoder_sha:
                raise ValueError(f"decoder changed while evaluating {name}")
    runner = pinned_runner()
    config = read_json(DIRECT_CONFIG)
    _, split = runner.dataset_split(config["dataset"])
    for name in names:
        expected = model_hash(name, sources)
        meta = read_json(ROOT / GEN / name / "diag.config.json")
        done = read_json(ROOT / "ifeval" / name / "done.json")
        fingerprint = done["fingerprint"]
        if (
            meta["model_hash"] != expected
            or fingerprint["model"]["manifest_sha256"] != expected
            or fingerprint["decoder_sha256"] != decoder_sha
            or fingerprint["runner_sha256"] != plan["ifeval_runner_sha256"]
            or fingerprint["diagnostic"] != split["diagnostic"]
            or not all(done["preflight"]["top1"])
        ):
            raise ValueError(f"mismatched IFEval run for {name}")
    runner.report(split, names, DIRECT_CONFIG, ROOT / "ifeval", STEM + "_ifeval")
    keys = split["diagnostic"]
    instructions = read(REPORTS / (STEM + "_ifeval_per_item.csv"), keys)
    score = {
        **coding,
        "ifeval_direct": np.array(
            [[instructions[name][k]["strict"] for k in keys] for name in names], dtype=float
        ),
    }
    seen = {task: m.shape for task, m in score.items()}
    if seen != {task: (len(names), length) for task, length in plan["diagnostics"].items()}:
        raise ValueError(f"wrong diagnostic row count or axis order: {seen}")
    return names, score


def paired_summary(names, score, plan):
    rng = np.random.default_rng(plan["bootstrap_seed"])
    points, draws = {}, {}
    for task, matrix in score.items():
        ids = rng.integers(matrix.shape[1], size=(plan["bootstrap_reps"], matrix.shape[1]))
        points[task] = 100 * matrix.mean(axis=1)
        draws[task] = 100 * matrix[:, ids].mean(axis=2)
    points["equal_weight"] = np.mean(list(points.values()), axis=0)
    draws["equal_weight"] = np.mean(list(draws.values()), axis=0)
    refs = [*aliases(plan), plan.get("diagnostic_control", plan["candidates"][1])]
    rows = []
    for i, name in enumerate(names):
        for task, values in points.items():
            for ref in refs:
                j = names.index(ref)
                lo, hi = np.percentile(draws[task][i] - draws[task][j], (2.5, 97.5))
                rows.append(
                    {
                        "model": name,
                        "reference": ref,
                        "task": task,
                        "score_pct": float(values[i]),
                        "difference_pp": float(values[i] - values[j]),
                        "paired_95_low_pp": float(lo),
                        "paired_95_high_pp": float(hi),
                    }
                )
    return rows


def decision(names, score, paired, plan):
    gate = plan["advance_if_all"]
    counts = {
        name: {task: int(matrix[i].sum()) for task, matrix in score.items()} for i, name in enumerate(names)
    }
    anchor = counts[plan["anchor"]]
    historical = counts[plan["reference_mean"]]
    gap = max(0, anchor["gsm_diag"] - historical["gsm_diag"])
    math_floor = max(
        anchor["gsm_diag"] - gate["maximum_gsm_diagnostic_loss_vs_code"],
        math.ceil(anchor["gsm_diag"] - (1 - gate["restore_fraction_of_code_mean_gsm_gap"]) * gap),
    )
    floors = {
        "gsm_diag": math_floor,
        "mbpp_diag": anchor["mbpp_diag"] + gate["minimum_mbpp_diagnostic_gain_vs_code"],
        "ifeval_direct": anchor["ifeval_direct"] + gate["minimum_ifeval_diagnostic_gain_vs_code"],
    }
    lookup = {(r["model"], r["task"], r["reference"]): r for r in paired}
    rows = []
    for name in plan["candidates"]:
        bound = lookup[name, "ifeval_direct", plan["anchor"]]["paired_95_low_pp"]
        meets = {k: counts[name][k] >= v for k, v in floors.items()}
        meets["ifeval_direction"] = bound > 0
        rows.append(
            {
                "model": name,
                "counts": counts[name],
                "meets": meets,
                "ifeval_95_low_pp": bound,
                "joint_pass": all(meets.values()),
                "equal_weight": lookup[name, "equal_weight", plan["anchor"]]["score_pct"],
            }
        )
    eligible = [d for d in rows if d["joint_pass"]]
    return floors, rows, max(eligible, key=lambda r: r["equal_weight"])["model"] if eligible else None


def main():
    plan = read_json(PLAN)
    lock = verify_lock(plan)
    names, score = read_diagnostic(plan, lock)
    paired = paired_summary(names, score, plan)
    write_table(REPORTS / (STEM + "_paired.csv"), paired)
    write_table(REPORTS / (STEM + "_coding_per_item.csv"), item_report(names, ROOT))
    floors, rows, selected = decision(names, score, paired, plan)
    result = {
        "plan_sha256": sha(PLAN),
        "paired_score_sha256": sha(REPORTS / (STEM + "_paired.csv")),
        "minimum_correct_by_task": floors,
        "diagnostic_counts": {
            name: {task: int(matrix[i].sum()) for task, matrix in score.items()}
            for i, name in enumerate(names)
        },
        "evaluated_candidates": rows,
        "selected": selected,
    }
    if DECISION.exists() and read_json(DECISION) != result:
        raise ValueError("the frozen anchor-selection decision would change")
    write_json(DECISION, result)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
