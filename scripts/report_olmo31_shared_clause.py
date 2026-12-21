"""Verify and pair the three native prompt-effect experiments."""

from pathlib import Path
from statistics import median

import numpy as np

from scripts import audit_olmo31_clause_cache_autonomous as cache_free
from scripts import audit_olmo31_clause_cache_factor as cache
from scripts import audit_olmo31_clause_cache_interaction as intersection
from scripts import audit_olmo31_shared_clause_residual as shared
from scripts import eval_olmo31_clause_answer_boundary as boundary
from scripts import eval_olmo31_clause_without_seed as unseeded
from scripts.ifeval_run import sha, verify, write_json

READ = shared.READ


def opened(chunk):
    verify(Path(chunk["raw"]), chunk["raw_sha256"])
    raw = READ(chunk["raw"])
    return raw if isinstance(raw, dict) else {q["id"]: q for q in raw}


def first_change(left, right):
    return next((i for i, (a, b) in enumerate(zip(left, right)) if a != b),
                min(len(left), len(right)) if len(left) != len(right) else None)


def evaluate(arms):
    original = opened(arms["original"])
    paired = {}
    for arm, values in arms.items():
        current = opened(values)
        if set(current) != set(original):
            raise ValueError("Native arms do not cover the same cases")
        shifts = [first_change(original[k]["tokens"], current[k]["tokens"]) for k in original]
        changes = [i for i in shifts if i is not None]
        gains = [k for k in current if current[k]["correct"] and not original[k]["correct"]]
        losses = [k for k in current if original[k]["correct"] and not current[k]["correct"]]
        paired[arm] = {"total": len(current), "executed": sum(q["correct"] for q in current.values()),
                       "strict": sum(q["strict"] for q in current.values()), "gain_ids": gains, "loss_ids": losses,
                       "matching_token_lists": len(shifts) - len(changes),
                       "median_first_change_zero_based": median(changes) if changes else None}
    return paired


def check(path, lock):
    receipt = READ(path)
    verify(lock, receipt["protocol_sha256"])
    return receipt


def summarize_boundary(cohort, pins):
    by_model, individual = {}, {}
    for role in boundary.ROLES:
        arms = {}
        for name in ("original_break", "direct_break"):
            path = boundary.REPORT / f"{role}_{cohort}_{name}.json"
            pins.append(path)
            arms[name] = opened(check(path, boundary.LOCK))
        if set(arms["original_break"]) != set(arms["direct_break"]):
            raise ValueError("Unpaired answer-boundary formats")
        ids = sorted(arms["original_break"])
        by_model[role] = {
            metric: np.array([[arm[q][metric] for arm in arms.values()] for q in ids], dtype=float).mean(axis=1)
            for metric in ("correct", "strict")
        }
        individual[role] = {name: {"executed": sum(q["correct"] for q in rows.values()),
                                   "strict": sum(q["strict"] for q in rows.values()), "total": len(rows)}
                            for name, rows in arms.items()}
    rng = np.random.default_rng(4096)
    draws = rng.integers(len(ids), size=(30000, len(ids)))
    paired = {}
    for metric in ("correct", "strict"):
        x = by_model["fusion_unrestricted"][metric]
        a, b = (by_model[r][metric] for r in ("code31", "math31"))
        diff = (x[draws].mean(axis=1) - np.maximum(a[draws].mean(axis=1), b[draws].mean(axis=1)))*100
        paired[metric] = {"strongest_intact_difference": float((x.mean() - max(a.mean(), b.mean()))*100),
                          "ci95": np.quantile(diff, (.025, .975)).tolist()}
    return {"models": individual, "paired": paired}


def main():
    comparison = {"state": {}, "cache": {}, "free": {}, "intersection": {},
                  "cache_without_seed": {}, "answer_boundary": {}}
    pins = []
    for cohort in (shared.DEVELOPMENT, shared.HELD):
        f = shared.REPORT / f"{cohort}.json"
        state = check(f, shared.LOCK)
        pins.append(f)
        cases = state["geometry"]["per_case"].values()
        comparison["state"][cohort] = {"arms": evaluate(state["arms"]),
                                       "median_shared_cosine": median(
                                           q["shared_on_actual_difference_cosine"] for q in cases),
                                       "max_opposite_energy_error": max(
                                           q["opposite_relative_energy_error"] for q in cases)}
        f = cache.REPORT / f"{cohort}.json"
        factor = check(f, cache.LOCK)
        pins.append(f)
        if factor["all_cache_reproduces_tokens_count"] != len(factor["arms"]["original"]["outcomes"]):
            raise ValueError("Whole-cache replay did not cover all native samples")
        results = evaluate(factor["arms"])
        for arm, metrics in results.items():
            v = factor["arms"][arm]
            metrics["key_value_energy"] = [sum(layer[c] for layer in v["per_layer_key_value_energy"])
                                           for c in (0, 1)]
            metrics["changed_cache_values"] = v["changed_cache_values"]
        comparison["cache"][cohort] = results
        for name, study in (("intersection", intersection), ("cache_without_seed", cache_free)):
            f = study.REPORT / f"{cohort}.json"
            pins.append(f)
            comparison[name][cohort] = evaluate(check(f, study.LOCK)["arms"])
        for role in unseeded.ROLES:
            arms = {}
            for variant in ("original", "direct", *unseeded.STEMS):
                f = unseeded.REPORT / f"{role}_{cohort}_{variant}.json"
                pins.append(f)
                arms[variant] = check(f, unseeded.LOCK)
            comparison["free"].setdefault(role, {})[cohort] = evaluate(arms)
        comparison["answer_boundary"][cohort] = summarize_boundary(cohort, pins)
    write_json(shared.REPORT / "comparison.json", {"pins": {str(p): sha(p) for p in pins}, **comparison})
    for phase, items in comparison.items():
        for group, results in items.items():
            if phase == "free":
                for name, arms in results.items():
                    print(phase, group, name, {arm: m["executed"] for arm, m in arms.items()})
            elif phase == "answer_boundary":
                print(phase, group, results)
            else:
                print(phase, group, {arm: m["executed"] for arm, m in results.get("arms", results).items()})


if __name__ == "__main__":
    main()
