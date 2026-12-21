"""Summarize the existing fixed fusion and unchanged code archive at both math budgets."""

import numpy as np

from scripts import eval_olmo31_teacher_skew_long_budget as original
from scripts.ifeval_run import sha, verify, write_json


def summary(arrays, sample, candidate, teachers):
    point = {r: float(x.mean() * 100) for r, x in arrays.items()}
    draws = {r: 100 * x[sample].mean(axis=1) for r, x in arrays.items()}
    return contrast(point, draws, candidate, teachers)


def contrast(point, draws, candidate, teachers):
    reference = np.maximum.reduce([draws[r] for r in teachers])
    return {"pp": point[candidate] - max(point[r] for r in teachers),
            "paired95_pp": np.quantile(draws[candidate] - reference, (.025, .975)).tolist()}


def report():
    p = original.checked()
    archive = original.read(original.RESULT)
    verify(original.LOCK, archive["protocol_sha256"])
    math, raw, _ = original.score_arrays(p)
    if raw != archive["native_raw_sha256"]:
        raise ValueError("The already-sealed 1,024-token model results changed")
    samples, seed = p["bootstrap"]
    rng = np.random.default_rng(seed)
    codes = {}
    coding_ids = p["expected_ids"]["humaneval"]
    for role, metrics in math.items():
        for suffix in ("raw", "eos"):
            if not np.array_equal(metrics[f"clipped_512_{suffix}"], metrics[f"archived_512_{suffix}"]):
                raise ValueError(f"The short outcome changed within the long trajectories for {role}")
        code = [r for r in original.read_old(p["old_archive"][role]) if r["task"] == "humaneval"]
        parsed = {row["id"]: row["correct"] for row in code}
        if len(code) != len(coding_ids) or set(parsed) != set(coding_ids):
            raise ValueError(f"The archived HumanEval set changed for {role}")
        codes[role] = np.array([parsed[i] for i in coding_ids])
    math_boot = rng.integers(len(p["expected_ids"]["gsm8k"]), size=(samples, len(p["expected_ids"]["gsm8k"])))
    code_boot = rng.integers(len(coding_ids), size=(samples, len(coding_ids)))
    names = ("native_1024_raw", "native_1024_eos", "archived_512_eos")
    math_results = {name: {role: summary({r: values[name] for r, values in math.items()}, math_boot,
                                        role, original.TEACHERS) for role in ("fixed_masked", "reverse_skew")}
                    for name in names}
    joint = {}
    for metric in ("native_1024_eos", "archived_512_eos"):
        pts = {r: float((math[r][metric].mean() + codes[r].mean()) * 50) for r in math}
        sims = {r: (math[r][metric][math_boot].mean(axis=1) + codes[r][code_boot].mean(axis=1)) * 50 for r in math}
        joint[metric] = contrast(pts, sims, "fixed_masked", original.TEACHERS)
    out = {"protocol_sha256": sha(original.LOCK), "native_scores_sha256": sha(original.RESULT),
           "per_case_512_judgments_match_long_clip": True,
           "unchanged_HumanEval_execution_pass": {r: int(x.sum()) for r, x in codes.items()},
           "math_vs_resampled_strongest_teacher": math_results,
           "descriptive_math_eos_and_original_HumanEval_joint_fixed_fusion": joint}
    target = original.REPORT / "fixed_reference.json"
    write_json(target, out)
    print(target, out, flush=True)


if __name__ == "__main__":
    report()
