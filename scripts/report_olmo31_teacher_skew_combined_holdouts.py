"""Combine the completed held-out suites descriptively with equal task weights."""

from pathlib import Path

import numpy as np

from scripts import eval_olmo31_fusion_independent_domains as original
from scripts import eval_olmo31_teacher_skew_independent as first
from scripts.ifeval_run import sha, verify, write_json

EXTERNAL = first.merge.REPORT / "external_domains"
OUT = first.merge.REPORT / "combined_holdouts.json"


def main():
    first.checked()
    path = EXTERNAL / "scores.json"
    ext = first.READ(path)
    verify(EXTERNAL / "protocol.json", ext["protocol_sha256"])
    verify(original.LOCK, ext["original_domain_protocol_sha256"])
    prior = first.READ(original.LOCK)
    math, _, rm = first.result_arrays(first.MATH_DIR, first.MATH_RAW,
                                      first.MATH_DIR / "checkpoints.json", "model_registry_sha256", "math")
    code, _, rc = first.result_arrays(first.CODE_DIR, first.CODE_RAW,
                                      first.CODE_DIR / "checkpoints.json", "registry_sha256", "code")
    if rm["models"] != rc["models"]:
        raise ValueError("The new holdout used a different physical registry per task")
    tasks = {"gsm8k_author": {r: math[r]["strict"] for r in first.MODELS},
             "mbpp_author": {r: code[r]["executed"] for r in first.MODELS}}
    for domain, label in (("math", "math500_scalar"), ("code", "lbpp_python")):
        ids = [x["row"]["id"] for x in prior["cohorts"][domain]]
        aligned = {}
        for role in first.MODELS:
            raw = ext["per_item"][role][domain]
            by_id = {r["id"]: r["primary"] for r in raw}
            if len(raw) != len(ids) or set(by_id) != set(ids):
                raise ValueError("A role lost the paired original external IDs")
            aligned[role] = np.array([by_id[i] for i in ids], dtype=np.int8)
        tasks[label] = aligned
    rng = np.random.default_rng(20261219)
    point = {r: 0.0 for r in first.MODELS}
    boot = {r: np.zeros(10000) for r in first.MODELS}
    for values in tasks.values():
        count = len(values[first.MODELS[0]])
        draw = rng.integers(count, size=(10000, count))
        for role, a in values.items():
            point[role] += a.mean() / len(tasks)
            boot[role] += a[draw].mean(1) / len(tasks)
    candidate, reverse = first.merge.ROLES
    references = [(r, point[r], boot[r]) for r in ("fixed_masked", reverse)]
    references.append(("strongest_complete_teacher", max(point["code31"], point["math31"]),
                       np.maximum(boot["code31"], boot["math31"])))
    intervals = {role: {"pp": float(100 * (point[candidate] - mean)),
                        "paired95_pp": (100 * np.quantile(boot[candidate] - samples, (.025, .975))).tolist()}
                 for role, mean, samples in references}
    sources = (Path(__file__), first.OUT, path, first.LOCK, EXTERNAL / "protocol.json")
    write_json(OUT, {"sources": {str(f): sha(f) for f in sources},
                     "tasks": {t: {r: [int(x.sum()), len(x)] for r, x in v.items()} for t, v in tasks.items()},
                     "means_percent": {r: 100 * float(v) for r, v in point.items()}, "comparisons": intervals,
                     "scope": "Post-hoc combination. Equal task weights and paired resampling within each frozen "
                              "task. Each resample selects a whole source teacher across all four tasks. "
                              "Original separate evaluation decisions remain the primary evidence."})
    print(intervals, flush=True)


if __name__ == "__main__":
    main()
