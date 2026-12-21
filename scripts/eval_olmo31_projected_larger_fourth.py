"""Matched fourth arithmetic replay of the original and projected 1.612% checkpoints."""

import argparse
import fcntl
from pathlib import Path
from unittest.mock import patch

from scripts import eval_olmo31_compact_arithmetic_holdout as fourth
from scripts import eval_olmo31_native_math_holdout as native
from scripts import export_olmo31_projected_axes_larger_transfer as artifact
from scripts.ifeval_run import sha, verify, write_json

ROLE = artifact.ROLE
BASE = "larger_compact"
REPORT = artifact.REPORT / "matched_fourth"
WORK = artifact.WORK / "matched_fourth"
LOCK = REPORT / "protocol.json"
READ = artifact.read


def freeze():
    if not fourth.LOCK.is_file():
        raise ValueError("The original fourth panel must already be frozen")
    original = fourth.freeze()
    verify(artifact.LARGER, artifact.PINS[artifact.LARGER])
    baseline, _, _ = artifact.registered(artifact.LARGER)
    receipt = READ(artifact.CHECKPOINTS)
    audit = artifact.REPORT / "physical_audit.json"
    verify(audit, receipt["physical_audit_sha256"])
    verify(artifact.LOCK, receipt["protocol_sha256"])
    verify(artifact.CONSTRUCTION, receipt["construction_sha256"])
    material = READ(audit)
    target = native.model_record(receipt["models"][ROLE])
    if (
        baseline != native.model_record(baseline)
        or baseline["parameters"] != artifact.PARAMETERS
        or baseline["parameters"] != target["parameters"]
        or baseline["metadata"] != target["metadata"]
        or target["shards"] != {artifact.MODEL: material["model_sha256"]}
        or not material["standalone"]
        or material["physical_parameters_removed"] != artifact.REMOVED
        or any(role in original["models"] for role in (BASE, ROLE))
        or target["metadata"]["tokenizer.json"]
        != original["models"][original["primary_reference"]]["metadata"]["tokenizer.json"]
    ):
        raise ValueError("Expected the identical independent 1.612% body and original fourth tokenizer")
    plan = original | {
        "models": original["models"] | {BASE: baseline, ROLE: target},
        "matched_fourth_pins": {
            str(path): sha(path)
            for path in (Path(__file__), fourth.LOCK, artifact.CHECKPOINTS, artifact.LARGER, audit)
        },
        "matched_fourth_same_topology_reference": BASE,
        "matched_fourth_scope": (
            "Paired evaluation of the already published projected model and its physical pre-overlay parent. "
            "Reuses the original fourth case digest, B8 layout, decoding, strict grader, task bootstrap and "
            "minus-five-point threshold. Original registry and primary comparator remain intact. No model "
            "selection; the fourth panel has previously been evaluated for other artifacts."
        ),
    }
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
    with (WORK / "freeze.lease").open("a") as lock_file:
        fcntl.flock(lock_file, fcntl.LOCK_EX)
        if LOCK.exists() and READ(LOCK) != plan:
            raise ValueError("The archived fourth panel or paired model identity changed")
        if not LOCK.exists():
            write_json(LOCK, plan)
    return plan


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("freeze", "run", "report"))
    cli.add_argument("--group", choices=native.GROUPS)
    cli.add_argument("--role", choices=(BASE, ROLE))
    args = cli.parse_args()
    plan = freeze()
    with patch.multiple(native, REPORT=REPORT, WORK=WORK, LOCK=LOCK, ROWS=fourth.ROWS):
        if args.stage == "run":
            if args.group is None or args.role is None:
                cli.error("Run requires one frozen role and wording")
            gpu = native.GROUPS.index(args.group)
            lease = native.native.official.linear.WORK.parent / f"cuda{gpu}.lease"
            with lease.open("a") as device:
                fcntl.flock(device, fcntl.LOCK_EX | fcntl.LOCK_NB)
                native.run(plan, args.role, args.group, gpu)
        elif args.stage == "report":
            with patch.object(native, "BASE", BASE):
                native.compare(plan, (ROLE,))
        else:
            print(LOCK, sha(LOCK), flush=True)


if __name__ == "__main__":
    main()
