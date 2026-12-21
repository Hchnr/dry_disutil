"""Paired, stratified arithmetic comparison of the fixed late-rank counterfactuals."""

from pathlib import Path

import numpy as np

from scripts import eval_olmo31_late_rank_qk_residual as trial
from scripts.ifeval_run import sha, verify


def contrast(a, b, choices):
    combined = []
    samples = []
    for one, two, draws in zip(a, b, choices, strict=True):
        d = np.asarray(one - two, dtype=float)
        combined.append(d)
        samples.append(d[draws].mean(1))
    dots = 100 * np.stack(samples).mean(0)
    return {
        "delta_pp": 100 * float(np.stack(combined).mean()),
        "ci95_pp": np.quantile(dots, (.025, .975)).tolist(),
        "gains_and_losses_per_cohort": [[int((d > 0).sum()), int((d < 0).sum())] for d in combined],
    }


def metric(endpoint, key, name):
    x, y = endpoint[key]
    if name == "near":
        return x
    if name == "far":
        return y
    if name == "far_minus_near":
        return y - x
    return (x + y) * .5


def compare():
    assembled, evidence, counts = [], {}, {}
    suites = ("original", "replication")
    for suite in suites:
        plan = trial.freeze(suite)
        directory, _, lock = trial.roots(suite)
        reported = trial.READ(directory / "comparison.json")
        verify(lock, reported["protocol_sha256"])
        outcomes, receipts = trial.math_results(suite, plan)
        if receipts != reported["packets"]:
            raise ValueError(f"Changed public packet digest for {suite}")
        evidence[str(directory / "comparison.json")] = sha(directory / "comparison.json")
        evidence[str(lock)] = sha(lock)
        counts[suite] = reported["counts"]
        assembled.append(outcomes)
    left, right = set(assembled[0]), set(assembled[1])
    if left != right:
        raise ValueError("The two panels have a different role inventory")
    seed = 9024680
    draws = np.random.default_rng(seed).integers(48, size=(2, 30000, 48))
    pairs = {}
    for arm in trial.ROLES:
        pairs[arm] = {}
        for role in sorted(left - {arm}):
            pairs[arm][role] = {
                key: {name: contrast([metric(x[arm], key, name) for x in assembled],
                                     [metric(x[role], key, name) for x in assembled], draws)
                      for name in ("near", "far", "pooled", "far_minus_near")}
                for key in ("strict", "explicit_correct", "natural_eos")
            }
    output = {
        "pins": {str(Path(__file__)): sha(Path(__file__))} | evidence,
        "counts": counts, "two_cohort_paired": pairs, "seed": seed,
        "scope": (
            "Secondary stratified bootstrap of the two previously observed distance cohorts, using "
            "within-source resampling of the original 48 near/far task pairs and an equal contribution "
            "from each cohort. Report strict, explicit integer and natural EOS outcomes independently."
        ),
    }
    file = trial.artifact.REPORT / "cross_cohort" / "comparison.json"
    trial.WRITE(file, output)
    action = trial.OLD.ACTION
    print(file, sha(file), {r: a[action]["strict"] for r, a in pairs.items()}, flush=True)


if __name__ == "__main__":
    compare()
