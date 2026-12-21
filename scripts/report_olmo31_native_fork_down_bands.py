"""Test transfer across original branch cases before using depth bands for a student."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from scripts import audit_olmo31_native_fork_down_bands as experiment
from scripts.ifeval_run import sha, verify, write_json

PLAN = experiment.REPORT / "analysis_protocol.json"
OUT = experiment.REPORT / "aggregate.json"
DEPTHS = tuple(name for name in experiment.BANDS if name != "all")
GUARD_MIN = 10


def freeze():
    _, first = experiment.freeze()
    if PLAN.exists():
        locked = experiment.read(PLAN)
        for filename, digest in locked["sources"].items():
            verify(Path(filename), digest)
        return first, locked
    lock = {
        "sources": {str(p): sha(p) for p in (Path(__file__), experiment.LOCK)},
        "policy": "The natural teacher supporting each fork is declared before replay. Pick one fixed 8-layer "
                  "band per teacher family by leave-one-fork-out on equal-size bands. Keep at least 10 of 12 "
                  "ordinary successful code choices. Use the opposite teacher at the same band as the "
                  "mechanistic comparator. A global all-down arm measures composition; it does not enter "
                  "8-layer model selection.",
        "guard_min": GUARD_MIN,
        "rank": "Train-case top1 corrections, then number of strictly improved target margins, then median "
                "target margin improvement, then earliest band.",
        "followup": "Before writing a student, require at least four leave-one-out exact target corrections, "
                    "more corrections than the opposite teacher at identical depth, and a corrected state "
                    "for each donor family. This is an engineering threshold and not a task-score claim.",
    }
    write_json(PLAN, lock)
    return first, lock


def margin(row, role, depth):
    return row["donors"][role][depth]["target_minus_original"] - row["anchor"]["target_minus_original"]


def pick(rows, depths, role):
    def value(depth):
        changes = [margin(row, role, depth) for row in rows]
        return (sum(row["donors"][role][depth]["top1"] == row["target"] for row in rows),
                sum(x > 0 for x in changes), float(np.median(changes)))
    return max(depths, key=value)


def report():
    first, lock = freeze()
    if OUT.exists():
        verify(PLAN, experiment.read(OUT)["analysis_protocol_sha256"])
        return
    sample, fingerprints, cases = [], {}, {}
    for split in experiment.forks.SPLITS:
        path = experiment.REPORT / f"{split}.json"
        receipt = experiment.read(path)
        verify(experiment.LOCK, receipt["protocol_sha256"])
        registered = first["positions"][split]
        rows = receipt["rows"]
        if receipt["split"] != split or Counter((r["id"], r["position"]) for r in rows) != Counter(
            (r["id"], r["position"]) for r in registered
        ):
            raise ValueError("The analysis requires the complete exact replay inventory")
        sample.extend(row | {"split": split} for row in rows)
        cases[split] = receipt["restored_native_rows"]
        fingerprints[split] = sha(path)
    forks = [row for row in sample if "target" in row]
    guards = [row for row in sample if "target" not in row]
    if len(forks) != 10 or len(guards) != 12:
        raise ValueError("Unmatched numbers of native fork or guard positions")
    eligible, table = {}, {}
    for role in experiment.DONORS:
        by_role = [row for row in forks if row["family"] == role]
        table[role] = {}
        eligible[role] = []
        for name in experiment.BANDS:
            retained = sum(row["donors"][role][name]["top1"] == row["original_token"] for row in guards)
            outcome = sum(row["donors"][role][name]["top1"] == row["target"] for row in by_role)
            effects = [margin(row, role, name) for row in by_role]
            table[role][name] = {"corrected_forks": outcome, "donor_forks": len(by_role),
                                 "retained_code_guards": retained, "changes_by_fork": effects,
                                 "mean_margin_change": float(np.mean(effects))}
            if name in DEPTHS and retained >= lock["guard_min"]:
                eligible[role].append(name)
    records = []
    for row in forks:
        role = row["family"]
        others = [r for r in forks if r["family"] == role and (r["id"], r["position"]) != (row["id"], row["position"])]
        other_teacher = next(r for r in experiment.DONORS if r != role)
        chosen = pick(others, eligible[role], role) if others and eligible[role] else None
        records.append(
            {key: row[key] for key in ("split", "id", "position", "family", "original_token", "target")} | {
                "depth_selected_without_this_fork": chosen,
                "target_margin_change": margin(row, role, chosen) if chosen else 0.,
                "opposite_teacher_margin_change": margin(row, other_teacher, chosen) if chosen else 0.,
                "target_flip": bool(chosen and row["donors"][role][chosen]["top1"] == row["target"]),
                "opposite_teacher_flip": bool(chosen and row["donors"][other_teacher][chosen]["top1"] == row["target"]),
                "all_down_minus_sum_of_local_changes": {
                    teacher: margin(row, teacher, "all") - sum(margin(row, teacher, depth) for depth in DEPTHS)
                    for teacher in experiment.DONORS
                },
            }
        )
    corrected = [row for row in records if row["target_flip"]]
    opposite = sum(row["opposite_teacher_flip"] for row in records)
    proof = {
        "analysis_protocol_sha256": sha(PLAN), "replay_sha256": fingerprints, "complete_native_replays": cases,
        "by_donor_and_band": table, "leave_one_out": records, "corrected": len(corrected),
        "opposite_corrected": opposite,
        "constructed_student_admitted": len(corrected) >= 4 and len(corrected) > opposite
                                       and set(row["family"] for row in corrected) == set(experiment.DONORS),
    }
    write_json(OUT, proof)
    print("leave-one-fork-out", len(corrected), "/", len(forks), "opposite comparator", opposite,
          "admit weights", proof["constructed_student_admitted"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "report"))
    args = parser.parse_args()
    (freeze if args.action == "freeze" else report)()
