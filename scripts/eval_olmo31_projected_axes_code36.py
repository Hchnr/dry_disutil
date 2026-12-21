"""Paired, fixed-model replication on the previously reported 36-function code bank."""

import argparse
import fcntl
from unittest.mock import patch

import numpy as np

from scripts import eval_olmo31_independent_compact_code as bench
from scripts import fit_olmo31_projected_math_axes as source
from scripts.ifeval_run import sha, verify, write_json

ROLE, REFS = f"{source.ROLE}_compact", bench.PRIMARY
REPORT, WORK = source.REPORT / "matched_code36", source.WORK / "matched_code36"
LOCK, READ = REPORT / "protocol.json", bench.READ
GPUS = dict(zip(bench.GROUPS, (2, 3), strict=True))


def freeze():
    old = bench.freeze()
    artifact = source.REPORT / source.ROLE / "checkpoints.json"
    registered = READ(artifact)
    verify(source.LOCK, registered["protocol_sha256"])
    verify(source.REPORT / f"{source.ROLE}.json", registered["construction_sha256"])
    if not READ(source.RESULT)["admitted"]:
        raise ValueError("The exact projected checkpoint failed its original source gate")
    record = bench.math_held.model_record(registered["models"][ROLE])
    small = old["models"][REFS[1]]
    if (
        record["parameters"] != small["parameters"]
        or record["metadata"]["config.json"] != small["metadata"]["config.json"]
        or record["metadata"]["tokenizer.json"] != small["metadata"]["tokenizer.json"]
    ):
        raise ValueError("The projected model changed the frozen two-line comparator's topology or tokenizer")
    plan = old | {
        "models": old["models"] | {ROLE: record},
        "source_protocol_sha256": sha(bench.LOCK),
        "source_artifact_sha256": sha(artifact),
        "references": list(REFS),
        "scope": "Read-only reuse of the existing 36-function registry, source-blind fixed physical "
        "program projection, unchanged strict contract, same paired task resamples.",
    }
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
    with (WORK / "freeze.lease").open("a") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX)
        if LOCK.exists():
            if READ(LOCK) != plan:
                raise ValueError("Existing matched replication changed")
        else:
            write_json(LOCK, plan)
    return old, plan


def run(plan, group):
    gpu = GPUS[group]
    lease = bench.native.official.linear.WORK.parent / f"cuda{gpu}.lease"
    with (
        lease.open("a") as handle,
        patch.multiple(
            bench, REPORT=REPORT, WORK=WORK, LOCK=LOCK, GROUPS=(group,), ROLES=(REFS[0], ROLE, bench.ROLES[2])
        ),
    ):
        fcntl.flock(handle, fcntl.LOCK_EX)
        bench.run(plan, ROLE, gpu)


def collected(role, group, original, plan):
    evidence, rows = {}, []
    items = READ(bench.ROWS)[group]
    if role == ROLE:
        cfg = (REPORT, WORK, LOCK, plan)
    else:
        cfg = (bench.REPORT, bench.WORK, bench.LOCK, original)
    with patch.multiple(bench, REPORT=cfg[0], WORK=cfg[1], LOCK=cfg[2]):
        for offset in range(0, len(items), plan["batch"]):
            ids = [q["id"] for q in items[offset : offset + plan["batch"]]]
            proof, _ = bench.packet(role, group, offset)
            evidence[str(proof)] = sha(proof)
            rows.extend(bench.read_packet(cfg[3], role, group, offset, ids))
    return {r["id"]: r for r in rows}, evidence


def compare(old, plan):
    outcomes, pins, counts, scores = {}, {}, {}, {}
    items = READ(bench.ROWS)
    ids = [row["id"] for row in items[bench.GROUPS[0]]]
    roots = [row["id"] for row in items[bench.GROUPS[1]]]
    if ids != roots or len(ids) != 36:
        raise ValueError("The 36 code cases have nonmatching wordings")
    for role in (*REFS, ROLE):
        by_group = {}
        for group in bench.GROUPS:
            r, receipts = collected(role, group, old, plan)
            by_group[group] = r
            pins.update(receipts)
        outcomes[role] = by_group
        score = np.array(
            [[by_group[group][key]["joint"] for key in ids] for group in bench.GROUPS], dtype=np.int8
        )
        scores[role] = score
        counts[role] = {
            "strict_total": int(score.sum()),
            "both_strict": int(score.all(0).sum()),
            "by_group": {
                g: {
                    "strict": int(score[i].sum()),
                    "executed": sum(r["correct"] for r in by_group[g].values()),
                    "eos": sum(r["finish"] == "eos" for r in by_group[g].values()),
                    "single_block": sum(r["single_python_block"] for r in by_group[g].values()),
                }
                for i, g in enumerate(bench.GROUPS)
            },
        }
    comparisons = {}
    rng = np.random.default_rng(plan["seed"])
    draw = rng.integers(len(ids), size=(plan["draws"], len(ids)))
    for role in REFS:
        diff = scores[ROLE] - scores[role]
        point = 100 * diff.mean(0)
        same = [
            (outcomes[ROLE][g][i], outcomes[role][g][i])
            for g in bench.GROUPS
            for i in ids
            if (outcomes[ROLE][g][i]["tokens"], outcomes[ROLE][g][i]["finish"])
            == (outcomes[role][g][i]["tokens"], outcomes[role][g][i]["finish"])
        ]
        comparisons[role] = {
            "delta_pp": float(point.mean()),
            "ci95_pp": np.quantile(point[draw].mean(1), [0.025, 0.975]).tolist(),
            "gains": int((diff > 0).sum()),
            "losses": int((diff < 0).sum()),
            "same_tokens_and_stop": len(same),
            "execution_differences_on_identical_paths": [
                new["id"] for new, prev in same if new["correct"] != prev["correct"]
            ],
        }
    write_json(
        REPORT / "comparison.json",
        {"protocol_sha256": sha(LOCK), "packets": pins, "counts": counts, "comparisons": comparisons},
    )
    print(counts, comparisons, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("freeze", "report", *bench.GROUPS))
    args = cli.parse_args()
    old, plan = freeze()
    if args.stage == "freeze":
        print(LOCK, sha(LOCK), flush=True)
    elif args.stage == "report":
        compare(old, plan)
    else:
        run(plan, args.stage)
