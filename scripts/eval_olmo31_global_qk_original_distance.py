"""Evaluate both frozen global Q/K artifacts on the original 48 distance pairs."""

import argparse
import fcntl
from pathlib import Path
from unittest.mock import patch

import numpy as np

from drydistill.olmo_independent_qk_residual import load_independent_qk_residual
from drydistill.olmo_shared_qk_residual import load_shared_qk_residual
from scripts import eval_olmo31_distance_arithmetic_holdout as old
from scripts import eval_olmo31_distance_arithmetic_replication as rep
from scripts import export_olmo31_global_independent_qk as independent
from scripts import export_olmo31_global_shared_qk as shared
from scripts import export_olmo31_shared_qk_residual as local
from scripts.ifeval_run import sha, verify

REPORT = independent.REPORT.parent / "original_distance"
WORK = independent.WORK / "original_distance"
LOCK = REPORT / "protocol.json"
NATIVE, READ, WRITE = old.native, independent.READ, independent.WRITE
ARMS = {independent.ROLE: (independent, load_independent_qk_residual),
        shared.ROLE: (shared, load_shared_qk_residual)}


def questions(bank):
    return {row["question"] for rows in bank.values() for row in rows}


def freeze():
    if LOCK.exists():
        plan = READ(LOCK)
        for path, digest in plan["pins"].items():
            verify(path, digest)
        return plan
    previous = old.freeze()
    other = READ(rep.ROWS)
    if questions(READ(old.ROWS)) & questions(other):
        raise ValueError("The two benchmark cohorts overlap in question text")
    baseline = previous["models"][old.ACTION]
    new = {}
    for role, (module, _) in ARMS.items():
        receipt = READ(module.RECEIPT)
        verify(module.LOCK, receipt["protocol_sha256"])
        model = receipt["models"][role]
        if model["parameters"] > baseline["parameters"] or (
            model["metadata"]["tokenizer.json"] != baseline["metadata"]["tokenizer.json"]
        ):
            raise ValueError("A global candidate unexpectedly changed parameter or tokenizer budget")
        new[role] = model
    peers = (old.REPORT / "comparison.json", local.REPORT / "comparison.json")
    verify(old.LOCK, READ(peers[0])["protocol_sha256"])
    verify(local.LOCK, READ(peers[1])["protocol_sha256"])
    paths = (Path(__file__), Path(NATIVE.__file__), old.LOCK, old.ROWS, rep.LOCK, rep.ROWS,
             local.LOCK, *peers, *(p for m, _ in ARMS.values() for p in (m.LOCK, m.RECEIPT)))
    plan = previous | {
        "pins": {str(p): sha(p) for p in paths},
        "models": previous["models"] | new,
        "scope": "Supplementary disjoint prompt bank after seeing independently authored replication "
                 "results. Run both unchanged global artifacts, report both paired distances, and "
                 "reuse fixed action, 1.612% and local shared packets without method selection.",
    }
    WORK.mkdir(exist_ok=True, parents=True, mode=0o700)
    WRITE(LOCK, plan)
    return plan


def run(plan, role, group, gpu):
    loader = ARMS[role][1]
    lease = NATIVE.native.official.linear.WORK.parent / f"cuda{gpu}.lease"
    with (
        patch.multiple(NATIVE, REPORT=REPORT, WORK=WORK, LOCK=LOCK, ROWS=old.ROWS, load_variable=loader),
        lease.open("a") as handle,
    ):
        fcntl.flock(handle, fcntl.LOCK_EX)
        NATIVE.run(plan, role, group, gpu)


def compare(plan):
    archive = READ(old.REPORT / "comparison.json")["packets"]
    archive |= READ(local.REPORT / "comparison.json")["receipts"]
    baseline = READ(old.LOCK)
    banks = READ(old.ROWS)
    ids = [r["id"] for r in banks[NATIVE.GROUPS[0]]]
    if any([r["id"] for r in banks[g]] != ids for g in NATIVE.GROUPS):
        raise ValueError("Archived near and far tasks differ in episode identity or order")
    locations = {role: (plan, REPORT, WORK, LOCK) for role in ARMS}
    locations |= {r: (baseline, old.REPORT, old.WORK, old.LOCK)
                  for r in (old.ACTION, old.BASE, old.LARGER)}
    local_plan = baseline | {"models": baseline["models"] | READ(local.RECEIPT)["models"]}
    locations[local.ROLE] = local_plan, local.REPORT, local.WORK, local.LOCK
    evidence, endpoints = {}, {}
    for role, (cohort, report, work, lock) in locations.items():
        with patch.multiple(NATIVE, REPORT=report, WORK=work, LOCK=lock, ROWS=old.ROWS):
            endpoints[role], packets = rep.gather(cohort, role, ids)
        if role not in ARMS and any(archive[p] != digest for p, digest in packets.items()):
            raise ValueError(f"A frozen reference packet changed for {role}")
        evidence |= packets
    draws = np.random.default_rng(plan["seed"]).integers(len(ids), size=(plan["draws"], len(ids)))
    counts = {r: {k: dict(zip(("near", "far"), values.sum(1).tolist(), strict=True))
                  for k, values in points.items()} for r, points in endpoints.items()}
    effects = {}
    for arm in ARMS:
        effects[arm] = {}
        for role, baseline_values in endpoints.items():
            if role == arm:
                continue
            near, far = endpoints[arm]["strict"] - baseline_values["strict"]
            effect = {label: rep.paired(vec, draws) for label, vec in (
                ("near", near), ("far", far), ("pooled", (near + far) / 2), ("far_minus_near", far - near),
            )}
            effect["far_gains_losses"] = [int((far > 0).sum()), int((far < 0).sum())]
            effects[arm][role] = effect
    result = {"protocol_sha256": sha(LOCK), "counts": counts, "paired": effects, "packets": evidence}
    WRITE(REPORT / "comparison.json", result)
    print(counts, effects, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "run", "compare"))
    parser.add_argument("--role", choices=ARMS)
    parser.add_argument("--group", choices=NATIVE.GROUPS)
    parser.add_argument("--gpu", type=int, choices=(0, 2, 3, 4))
    args = parser.parse_args()
    protocol = freeze()
    if args.stage == "run":
        if args.role is None or args.group is None or args.gpu is None:
            raise ValueError("Specify the registered role, arithmetic group and leased GPU")
        run(protocol, args.role, args.group, args.gpu)
    elif args.stage == "compare":
        compare(protocol)
    else:
        print(LOCK, sha(LOCK), flush=True)
