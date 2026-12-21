"""Compute equal-weight stratified paired intervals across both fixed distance cohorts."""

from pathlib import Path

import numpy as np

from scripts import eval_olmo31_global_qk_original_distance as original
from scripts import eval_olmo31_global_shared_qk as second
from scripts.ifeval_run import sha, verify

REPORT = original.REPORT / "cross_cohort"
NATIVE, READ, WRITE = original.NATIVE, original.READ, original.WRITE
INDEPENDENT, SHARED, LOCAL = original.independent.ROLE, original.shared.ROLE, original.local.ROLE
ACTION, WIDE = original.old.ACTION, original.old.LARGER
ROLES = (ACTION, WIDE, LOCAL, SHARED, INDEPENDENT)
COHORTS = ((original.REPORT, original.LOCK, original.old.ROWS), (second.REPORT, second.LOCK, second.AR.ROWS))
METRICS = ("strict", "explicit_correct", "natural_eos")


def read_cohort(report, lock, rows):
    proof = READ(report / "comparison.json")
    verify(lock, proof["protocol_sha256"])
    bank = READ(rows)
    ids = [r["id"] for r in bank[NATIVE.GROUPS[0]]]
    if any([r["id"] for r in bank[g]] != ids for g in NATIVE.GROUPS):
        raise ValueError("A cohort lost its paired-episode order")
    records = {r: {g: {} for g in NATIVE.GROUPS} for r in ROLES}
    for path, digest in proof["packets"].items():
        private = Path(path)
        role = private.parent.name
        if role not in records:
            continue
        verify(path, digest)
        packet = READ(private)
        verify(packet["raw"], packet["sha256"])
        group = private.stem.rsplit("_", 1)[0]
        records[role][group].update((row["id"], row) for row in READ(packet["raw"]))
    if any(set(group) != set(ids) for by_group in records.values() for group in by_group.values()):
        raise ValueError("A decoder packet is missing frozen episode receipts")
    return {
        r: {
            key: np.array([[criterion(g[i]) for i in ids] for g in by_group.values()], dtype=int)
            for key, criterion in (("strict", lambda row: row["strict"]),
                                   ("explicit_correct", lambda row: row["correct"]),
                                   ("natural_eos", lambda row: row["finish"] == "eos"))
        }
        for r, by_group in records.items()
    }


def main():
    first, replication = (read_cohort(*c) for c in COHORTS)
    if len(first[ACTION]["strict"][0]) != 48 or len(replication[ACTION]["strict"][0]) != 48:
        raise ValueError("The reported stratified statistic requires two equal-size 48-episode cohorts")
    aggregate = {}
    rng = np.random.default_rng(20261221)
    draws = rng.integers(48, size=(2, 30000, 48))
    for role in (INDEPENDENT, SHARED):
        aggregate[role] = {}
        for reference in ROLES:
            if role == reference:
                continue
            aggregate[role][reference] = {}
            for metric in METRICS:
                deltas = [co[role][metric] - co[reference][metric] for co in (first, replication)]
                estimates = {}
                for label, view in (
                    ("near", lambda d: d[0]), ("far", lambda d: d[1]), ("pooled", lambda d: d.mean(axis=0)),
                    ("far_minus_near", lambda d: d[1] - d[0]),
                ):
                    episodes = [view(d) for d in deltas]
                    means = [x[index].mean(axis=1) for x, index in zip(episodes, draws, strict=True)]
                    bootstrap = (means[0] + means[1]) * 50
                    change = (means[1] - means[0]) * 100
                    estimates[label] = {
                        "stratified_delta_pp": float(100 * np.mean(episodes)),
                        "ci95_pp": np.quantile(bootstrap, [.025, .975]).tolist(),
                        "original_delta_pp": float(100 * episodes[0].mean()),
                        "replication_delta_pp": float(100 * episodes[1].mean()),
                        "replication_minus_original_delta_pp": float(100 * (episodes[1].mean() - episodes[0].mean())),
                        "replication_minus_original_ci95_pp": np.quantile(change, [.025, .975]).tolist(),
                    }
                aggregate[role][reference][metric] = estimates
    counts = {r: {m: [first[r][m].sum(1).tolist(), replication[r][m].sum(1).tolist()]
                  for m in METRICS} for r in ROLES}
    paths = [Path(__file__), *(x for report, lock, rows in COHORTS for x in (report / "comparison.json", lock, rows))]
    outcome = {
        "pins": {str(path): sha(path) for path in paths}, "seed": 20261221, "draws": 30000,
        "scope": "Secondary equal-weight analysis across two authored cohorts, controlling between-cohort "
                 "sample composition during paired bootstrap. This is not a claim about arbitrary "
                 "long-context tasks. The old-bank supplement was declared after new-bank results, "
                 "with both global checkpoints unchanged.",
        "ordered_counts": ["original_near_far", "replication_near_far"], "counts": counts, "paired": aggregate,
    }
    path = REPORT / "comparison.json"
    WRITE(path, outcome)
    print(path, sha(path), counts, flush=True)


if __name__ == "__main__":
    main()
