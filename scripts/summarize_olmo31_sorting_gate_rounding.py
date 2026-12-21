"""Compare frozen gate-only program and math results with physical controls."""

from pathlib import Path

import numpy as np

from scripts import eval_olmo31_sorting_gate_rounding as evaluation
from scripts.ifeval_run import sha, write_json

original, fit = evaluation.original, evaluation.fit
study, REPORT = evaluation.study, evaluation.REPORT


def from_receipt(file, panel):
    rows = study.READ(file)["rows"]
    if isinstance(rows, list):
        return rows
    if panel in ("prospective", "historical_sort"):
        first, fourth = rows["1"], rows["4"]
        if [q["id"] for q in first] != [q["id"] for q in fourth]:
            raise ValueError(f"Different program order across native batch shapes in {file}")
        return [{"id": a["id"], "correct": a["correct"] and b["correct"], "strict": a["strict"] and b["strict"]}
                for a, b in zip(first, fourth, strict=True)]
    return rows["whole"]


def controls(panel):
    prev = original.control
    standard = prev.prior.fitted.previous.ROLE
    if panel == "prospective":
        return {r: REPORT / f"{r}_prospective.json" for r in original.ROLES if r != original.fit.ROLE}
    if panel == "historical_sort":
        first = prev.prior.REPORT
        return {r: first / f"{r}_sort.json" for r in ("fixed_masked", "code31", "math31", standard)} | {
            "margin_weighted": prev.REPORT / "margin_weighted_sort.json",
        }
    if panel == "historical_mbpp":
        return {r: prev.REPORT / f"{r}_fresh.json" for r in ("fixed_masked", "code31", "math31", "margin_weighted")}
    if panel == "human":
        return {r: prev.archived(r, "human") for r in ("fixed_masked", standard)} | {
            "margin_weighted": prev.REPORT / "margin_weighted_human.json",
        }
    return {r: original.math.REPORT / f"{r}.json" for r in ("fixed_masked", "code31", "math31")} | {
        "margin_weighted": prev.REPORT / "margin_weighted_math.json",
    }


def score_panel(groups, roles, rng, draws):
    keys = sorted(set(groups))
    masks = [np.asarray(groups) == key for key in keys]
    indices = rng.integers(len(keys), size=(draws, len(keys)))
    results = {}
    for metric in ("correct", "strict"):
        if any(metric not in q for rows in roles.values() for q in rows):
            continue
        values = {role: np.asarray([q[metric] for q in rows], dtype=bool) for role, rows in roles.items()}
        fractions = {role: np.asarray([np.mean(scores[mask]) for mask in masks]) for role, scores in values.items()}
        counts = {role: int(scores.sum()) for role, scores in values.items()}
        references = {r: [r] for r in roles if r != fit.ROLE}
        if "code31" in roles and "math31" in roles:
            references["best_complete_teacher"] = ["code31", "math31"]
        target = fractions[fit.ROLE]
        paired = {}
        for name, refs in references.items():
            comparison = np.maximum.reduce([fractions[role][indices].mean(1) for role in refs])
            distributions = 100 * (target[indices].mean(1) - comparison)
            stat = {"delta_pp": float(100 * (target.mean() - max(fractions[role].mean() for role in refs))),
                    "ci95_pp": np.quantile(distributions, [.025, .975]).tolist()}
            if len(refs) == 1:
                target_flags, reference_flags = values[fit.ROLE], values[name]
                ids = np.asarray([q["id"] for q in roles[fit.ROLE]])
                stat["gains"] = ids[target_flags & ~reference_flags].tolist()
                stat["losses"] = ids[~target_flags & reference_flags].tolist()
            paired[name] = stat
        results[metric] = {"counts": counts, "paired": paired}
    return results


def run():
    plan = evaluation.freeze()["registry"]
    files = [Path(__file__), evaluation.LOCK, evaluation.COLD]
    rng = np.random.default_rng(plan["bootstrap_seed"])
    evidence = {}
    for panel in ("prospective", *evaluation.REGRESSIONS):
        candidate = REPORT / f"{fit.ROLE}_{panel}.json"
        if not candidate.exists():
            continue
        references = {role: path for role, path in controls(panel).items() if path.exists()}
        references[fit.ROLE] = candidate
        files.extend(references.values())
        rows = {k: from_receipt(v, panel) for k, v in references.items()}
        ids = [q["id"] for q in rows[fit.ROLE]]
        if any([q["id"] for q in result] != ids for result in rows.values()):
            raise ValueError(f"Mismatched task identities for {panel}")
        if panel in ("prospective", "historical_sort"):
            cases = study.READ(Path(plan[panel]))
            if [q["id"] for q in cases] != ids:
                raise ValueError(f"Task family mapping changed for {panel}")
            groups = [q["family"] for q in cases]
        else:
            groups = ids
        evaluated = score_panel(groups, rows, rng, plan["draws"])
        evidence[panel] = {"n": len(ids), **evaluated}
        print(panel, {k: v["counts"] for k, v in evaluated.items()}, flush=True)
    result = {"pins": {str(p): sha(p) for p in files}, "panels": evidence}
    write_json(REPORT / "rounding_paired.json", result)
    return result


if __name__ == "__main__":
    run()
