"""Exploratory cross-cohort contrasts from previously frozen OLMo packet receipts."""

from pathlib import Path

import numpy as np

from scripts import eval_olmo31_distance_arithmetic_holdout as original
from scripts import eval_olmo31_distance_arithmetic_replication as replication
from scripts.ifeval_run import sha, verify

REPORT = replication.REPORT / "across_cohorts"
OLD_ROWS = original.REPORT / "ffn_funded_qk"
OLD_SUMMARY = OLD_ROWS / "comparison.json"
NEW_SUMMARY = replication.REPORT / "comparison_frequency_repair_5098_matched_control_5098_joint_repair_5098.json"
GROUPS = original.native.GROUPS
READ, WRITE = original.READ, original.qk.factorial.write_once


def packet_series(root, role, group, pins):
    ordered = {}
    for start in range(0, 48, 8):
        report = root / role / f"{group}_{start:02d}.json"
        verify(report, pins[str(report)])
        receipt = READ(report)
        verify(receipt["raw"], receipt["sha256"])
        rows = READ(receipt["raw"])
        if len(rows) != 8 or ordered.keys() & {row["id"] for row in rows}:
            raise ValueError(f"Repeated or missing physical lanes in {report}")
        ordered.update((row["id"], row["strict"]) for row in rows)
    return ordered


def tallies(assignments, pins):
    values, keys = {}, None
    for name, (report, role) in assignments.items():
        rows = [packet_series(report, role, group, pins) for group in GROUPS]
        if keys is None:
            keys = list(rows[0])
        if any(set(r) != set(keys) for r in rows) or len(keys) != 48:
            raise ValueError("Native arithmetic comparison requires identical underlying case IDs")
        values[name] = np.asarray([[group[k] for k in keys] for group in rows], dtype=int)
    return values, set(keys)


def effect(observed, sampled):
    return {
        "delta_pp": float(100 * np.mean(observed)),
        "ci95_pp": (100 * np.quantile(sampled, [.025, .975])).tolist(),
    }


def run():
    previous = READ(original.REPORT / "comparison.json")
    changed = READ(OLD_SUMMARY)
    fresh = READ(NEW_SUMMARY)
    verify(original.LOCK, previous["protocol_sha256"])
    verify(replication.LOCK, fresh["protocol_sha256"])
    before = {r: (original.REPORT, r) for r in (original.ACTION, original.LARGER)}
    after = {r: (replication.REPORT, r) for r in (original.ACTION, original.LARGER)}
    before["funded"] = (OLD_ROWS, "ffn_funded_high_quartile")
    after["funded"] = (replication.REPORT, "joint_repair_5098")
    all_receipts = previous["packets"] | changed["packets"]
    older, older_ids = tallies(before, all_receipts)
    newer, newer_ids = tallies(after, fresh["packets"])
    if not older_ids.isdisjoint(newer_ids):
        raise ValueError("Both cohorts must be independent original task sets")
    rng = np.random.default_rng(12701)
    samples = rng.integers(48, size=(2, 30000, 48))

    def contrast(left, right):
        diffs = [a[left] - a[right] for a in (older, newer)]
        near_far = [(d[1] - d[0]) for d in diffs]
        sampled_int = [d[s].mean(1) for d, s in zip(near_far, samples, strict=True)]
        strata = {}
        for label, vecs in (("near", [d[0] for d in diffs]), ("far", [d[1] for d in diffs]),
                            ("pooled_words", [d.mean(0) for d in diffs])):
            resampled = [d[s].mean(1) for d, s in zip(vecs, samples, strict=True)]
            strata[label] = effect(np.concatenate(vecs), (resampled[0] + resampled[1]) * .5)
        interaction_change = effect(
            near_far[1] - near_far[0], sampled_int[1] - sampled_int[0],
        )
        strata["cohort_change_in_distance_interaction"] = interaction_change
        strata["far_gains_losses_two_cohorts"] = [
            sum(int((d[1] > 0).sum()) for d in diffs), sum(int((d[1] < 0).sum()) for d in diffs),
        ]
        return strata

    out = {
        "pins": {str(p): sha(p) for p in (Path(__file__), original.REPORT / "comparison.json", OLD_SUMMARY, NEW_SUMMARY)},
        "scope": "Exploratory equal-cohort bootstrap with independent resampling of the 48 original tasks "
                 "within each cohort and their two distance conditions kept together. Distance, distractors "
                 "and task mechanisms differ between cohorts; the interaction change is a population comparison.",
        "task_counts": [48, 48], "replicates": 30000, "seed": 12701,
        "funded_minus_action": contrast("funded", original.ACTION),
        "action_minus_1612": contrast(original.ACTION, original.LARGER),
    }
    path = REPORT / "comparison.json"
    WRITE(path, out)
    print(path, sha(path), out["funded_minus_action"], out["action_minus_1612"], flush=True)


if __name__ == "__main__":
    run()
