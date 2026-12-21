"""Bind the admitted compact margin seed and both equal-budget ranking arms."""

import argparse
import fcntl
from pathlib import Path
from unittest.mock import patch

from scripts import eval_olmo31_near_margin_arithmetic_holdout as panel
from scripts.ifeval_run import sha, verify, write_json

native, READ = panel.native, panel.READ
SEED, KEY = "seed_compact", "program_math_margin_transport"
SOURCE = panel.CAPTURE.parents[1] / KEY / "checkpoints.json"
SOURCE_SHA = "70a22b866a7ed6ed95053419bb71bf94bc642f52dd6534a6eaed82474c1d50d6"
FIT = panel.CAPTURE.with_name("fit_protocol.json")
BANK_SHA = "105e0d5cca038101ac8e3b1ee10d8bf8e51f503f10d98eb8008bb97ecf2eed33"
REFERENCES = (panel.fifth.SMALL, SEED)
ARMS = {"candidate_compact": "program_unlabeled_exposure", "control_compact": "program_unlabeled_small_gap"}
COHORT = panel.REPORT / "seed_cohort.json"


def enrollment():
    plan = panel.freeze()
    verify(panel.LOCK, BANK_SHA)
    verify(SOURCE, SOURCE_SHA)
    source = READ(SOURCE)
    verify(SOURCE.parent.parent / "method.json", source["protocol_sha256"])
    construct = SOURCE.parent.parent / f"{KEY}.json"
    verify(construct, source["construction_sha256"])
    if READ(construct)["admitted"] is not True or READ(FIT)["roles"] != list(ARMS.values()):
        raise ValueError("The immutable source and rank rules must be eligible before enrollment")
    fit = READ(FIT)
    for path, digest in fit["pins"].items():
        verify(path, digest)
    physical = native.model_record(source["models"][f"{KEY}_compact"])
    original = plan["models"][REFERENCES[0]]
    if physical["parameters"] != original["parameters"] or physical["metadata"] != original["metadata"]:
        raise ValueError("The admitted seed and original reference must share the exact native topology")
    record = {
        "bank_protocol_sha256": BANK_SHA,
        "seed_receipt": str(SOURCE),
        "seed_receipt_sha256": SOURCE_SHA,
        "seed_model": physical,
        "references": list(REFERENCES),
        "fit_protocol_sha256": sha(FIT),
        "candidate_keys": ARMS,
        "scope": "The admitted BF16 margin head is the fixed shared seed. The original two-line model "
        "is a secondary reference. Compare exposure ranking and parent small-gap ranking with the "
        "same labelled-free probe capture and original native evaluation budget.",
    }
    with (panel.WORK / "seed_cohort.lease").open("a") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX)
        if COHORT.exists():
            if READ(COHORT) != record:
                raise ValueError("The frozen seed cohort identity changed")
        else:
            write_json(COHORT, record)
    return plan, record


def freeze_seed(plan):
    native.register(plan, SEED, SOURCE, SOURCE_SHA, f"{KEY}_compact")
    print(COHORT, sha(COHORT), flush=True)


def fit_record(cohort, family):
    path = FIT.parent / f"{family}.json"
    info = READ(path)
    verify(FIT, cohort["fit_protocol_sha256"])
    verify(FIT, info["protocol_sha256"])
    if info["admitted"] is not True or info["role"] != family:
        raise ValueError("An externally supplied arm is not the admitted preassigned rank rule")
    return info, sha(path)


def equal_budget(left, right):
    counts = {label: group["pairs"] for label, group in left["selection"].items()}
    matched = {label: group["pairs"] for label, group in right["selection"].items()}
    if (
        counts != matched
        or left["selected_pairs"] != right["selected_pairs"]
        or sum(counts.values()) != left["selected_pairs"]
        or left["capture_sha256"] != right["capture_sha256"]
    ):
        raise ValueError("The two preassigned rank rules do not share an equal capture and probe budget")
    return {
        "n_pairs": sum(counts.values()),
        "by_body_and_view": counts,
        "capture_receipts": left["capture_sha256"],
    }


def register_arm(plan, cohort, role, receipt, digest, key):
    expected = ARMS[role]
    path = Path(receipt)
    verify(path, digest)
    proof = READ(path)
    verify(FIT, proof["protocol_sha256"])
    info, info_sha = fit_record(cohort, expected)
    if key != f"{expected}_compact" or proof["construction_sha256"] != info_sha:
        raise ValueError("The compact receipt does not bind its preassigned admitted construction")
    other = next(name for name in ARMS.values() if name != expected)
    other_path = FIT.parent / f"{other}.json"
    if other_path.exists():
        equal_budget(info, READ(other_path))
    panel.fifth.register(plan, role, path, digest, key)
    print(role, sha(panel.REPORT / role / "model.json"), flush=True)


def compare(plan, cohort):
    constructions = {}
    for role, expected in ARMS.items():
        info, digest = fit_record(cohort, expected)
        registration = READ(panel.REPORT / role / "model.json")
        verify(registration["external_receipt"], registration["external_sha256"])
        receipt = READ(registration["external_receipt"])
        if registration["external_key"] != f"{expected}_compact" or receipt["construction_sha256"] != digest:
            raise ValueError("A scored arm differs from the protected rank-rule assignment")
        constructions[role] = info
    probe_budget = equal_budget(*constructions.values())
    banks = READ(panel.ROWS)
    ids = [r["id"] for r in banks[native.GROUPS[0]]]
    if len(ids) != plan["n_tasks"] or any([r["id"] for r in rows] != ids for rows in banks.values()):
        raise ValueError("Frozen original underlying IDs must match in every wording")
    values, packets = {}, {}
    for role in (*REFERENCES, *ARMS):
        values[role], receipts = panel.role_rows(plan, banks, role)
        packets.update(receipts)
    seed, _ = native.model_for(plan, SEED)
    if seed != cohort["seed_model"]:
        raise ValueError("The scored seed is not the registered pre-admitted margin head")
    roles = [
        (SEED, REFERENCES[0]),
        *((role, baseline) for role in ARMS for baseline in REFERENCES),
        tuple(ARMS),
    ]
    result = {
        "bank_protocol_sha256": BANK_SHA,
        "cohort_sha256": sha(COHORT),
        "equal_fit_probe_budget": probe_budget,
        "n_tasks": len(ids),
        "wording_order": list(native.GROUPS),
        "packets": packets,
        "comparisons": {
            f"{left}_vs_{right}": panel.paired(plan, banks, ids, values[left], values[right])
            for left, right in roles
        },
    }
    native.PRIVATE_WRITE(panel.WORK / "comparison_seed_cohort.json", result)
    print("Equal-budget seed cohort comparison sealed", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cases = cli.add_subparsers(dest="stage", required=True)
    cases.add_parser("enroll-seed")
    bind = cases.add_parser("register")
    bind.add_argument("role", choices=tuple(ARMS))
    bind.add_argument("receipt")
    bind.add_argument("sha256")
    bind.add_argument("key")
    cases.add_parser("compare")
    args = cli.parse_args()
    plan, cohort = enrollment()
    with patch.multiple(native, REPORT=panel.REPORT, WORK=panel.WORK, LOCK=panel.LOCK, ROWS=panel.ROWS):
        if args.stage == "enroll-seed":
            freeze_seed(plan)
        elif args.stage == "register":
            register_arm(plan, cohort, args.role, args.receipt, args.sha256, args.key)
        else:
            compare(plan, cohort)
