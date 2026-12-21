"""Rebuild and verify the active-set candidate after a source-pin mismatch."""

import argparse
from pathlib import Path
from unittest.mock import patch

import torch

from scripts import olmo3_batch_active_ulp as active
from scripts import olmo3_batch_transport_archive as archive
from scripts import olmo3_batch_transport_fit as joint
from scripts import olmo3_trajectory_consolidation as prior
from scripts.ifeval_run import sha, verify, write_json


REPORT = archive.REPORT / "active_discrete_replay"
LOCK = REPORT / "protocol.json"
FIT = REPORT / "fit.json"
VERIFIED = REPORT / "reloaded.json"
FREE = REPORT / "free.json"
ROLE = "joint_b1_b4_active_replay"
PREVIOUS_ROLE = active.ROLE
PREVIOUS_LOCK = active.LOCK
PREVIOUS_FIT = active.FIT


def freeze(gpu):
    if LOCK.exists():
        plan = prior.pinned(LOCK)
        if plan["gpu"] != gpu:
            raise ValueError("The replay must keep its registered verification device")
        if "replay_source_sha256" in plan:
            return plan
        if FIT.exists():
            raise ValueError("Incomplete replay protocol already has an unexpected fit")
    historical = prior.READ(PREVIOUS_LOCK)
    original_fit = prior.pinned(PREVIOUS_FIT)
    source = str(Path(active.__file__))
    earlier_source = historical["pins"].get(source)
    if not original_fit["published"] or earlier_source == sha(source):
        raise ValueError("There is no unreproduced earlier fit due to a source-pin mismatch")
    for name, expected in historical["pins"].items():
        if name != source:
            verify(Path(name), expected)
    with patch.multiple(active, REPORT=REPORT, LOCK=LOCK):
        active.freeze(gpu)
    plan = prior.pinned(LOCK)
    for key in set(historical) - {"pins", "scope"}:
        if plan.get(key) != historical[key]:
            raise ValueError(f"Replay changed a frozen construction choice: {key}")
    files = (Path(__file__), PREVIOUS_LOCK, PREVIOUS_FIT, archive.REPORT / f"{PREVIOUS_ROLE}.json")
    plan["pins"].update({str(path): sha(path) for path in files})
    plan["earlier_unavailable_source_sha256"] = earlier_source
    plan["replay_source_sha256"] = sha(source)
    plan["historical_fit_status"] = "Source-pin mismatch at reload. The new fit exports a separately named package."
    write_json(LOCK, plan)
    return plan


def compare_physical():
    old_path = archive.REPORT / f"{PREVIOUS_ROLE}.json"
    new_path = archive.REPORT / f"{ROLE}.json"
    old = prior.READ(old_path)
    new = prior.READ(new_path)
    ids = prior.freeze()["edited"]
    first = prior.head_rows(old, ids).view(torch.int16)
    second = prior.head_rows(new, ids).view(torch.int16)
    evidence = {"pins": {str(path): sha(path) for path in (FIT, old_path, new_path)},
                "differences_in_allowed_bf16_coordinates": int(torch.count_nonzero(first != second)),
                "model_weight_file_identical": old["files"]["model.safetensors"] == new["files"]["model.safetensors"]}
    write_json(REPORT / "replication.json", evidence)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit", "verify", "free"))
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()
    plan = freeze(args.gpu)
    with prior.gpu_lease(args.gpu) as device:
        if args.stage == "fit":
            with patch.multiple(active, REPORT=REPORT, LOCK=LOCK, FIT=FIT, ROLE=ROLE):
                accepted = active.fit(plan, device)["published"]
            if accepted:
                compare_physical()
        else:
            if not prior.pinned(FIT)["published"]:
                raise ValueError("The replay did not produce a candidate")
            previous, original = prior.freeze(), prior.pinned(joint.LOCK)
            with patch.multiple(joint, FIT=FIT, VERIFIED=VERIFIED, FREE=FREE, ROLE=ROLE):
                result = joint.verify_joint(original, previous, device) if args.stage == "verify" else joint.free_joint(previous, device)
            accepted = result["reload_pass" if args.stage == "verify" else "ready_for_public"]
        print("active replay", args.stage, accepted, flush=True)
        if not accepted:
            raise SystemExit(2)


if __name__ == "__main__":
    main()
