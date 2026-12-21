"""Compare the published 1.612% margin transport with both archived fourth controls."""

import argparse
import fcntl
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from scripts import eval_olmo31_compact_arithmetic_holdout as fourth
from scripts import eval_olmo31_native_math_holdout as native
from scripts import eval_olmo31_projected_axes_larger_transfer as paired
from scripts import eval_olmo31_projected_larger_fourth as archived
from scripts import score_olmo31_margin_transport_larger_utility as utility
from scripts.ifeval_run import sha, verify, write_json

ROLE = utility.ROLE
REPORT = utility.MATERIAL / "matched_fourth"
WORK = utility.WORK.with_name("matched_fourth")
LOCK = REPORT / "protocol.json"
READ = utility.READ
GPUS = dict(zip(native.GROUPS, (2, 3), strict=True))


def freeze():
    original = fourth.freeze()
    old = archived.freeze()
    old_comparison = archived.REPORT / f"comparison_{archived.BASE}_{archived.ROLE}.json"
    old_results = READ(old_comparison)
    verify(archived.LOCK, old_results["protocol_sha256"])
    if old_results["n_tasks"] != 36 or len(old_results["packets"]) != 20:
        raise ValueError("Both historical fourth-bench controls must be fully scored")
    for path, digest in old_results["packets"].items():
        verify(path, digest)
    physical = utility.model_sources()
    receipt = READ(physical.CHECKPOINTS)
    audit = utility.MATERIAL / "physical_audit.json"
    verify(audit, receipt["physical_audit_sha256"])
    verify(physical.CONSTRUCTION, receipt["construction_sha256"])
    verify(physical.LOCK, receipt["protocol_sha256"])
    verify(physical.LARGER, physical.PINS[physical.LARGER])
    verify(physical.SOURCE, physical.PINS[physical.SOURCE])
    model = native.model_record(receipt["models"][ROLE])
    material = READ(audit)
    if (
        len(old["models"].keys() - original["models"].keys()) != 2
        or model["parameters"] != physical.PARAMETERS
        or model["shards"] != {physical.MODEL: material["model_sha256"]}
        or not material["standalone"]
        or material["physical_parameters_removed"] != physical.REMOVED
        or any(
            old["models"][arm]["parameters"] != model["parameters"]
            or old["models"][arm]["metadata"] != model["metadata"]
            for arm in (archived.BASE, archived.ROLE)
        )
        or any(original[key] != old[key] for key in original.keys() - {"models"})
    ):
        raise ValueError("The fourth original protocol or 1.612% native comparison body changed")
    pins = (
        Path(__file__),
        Path(paired.__file__),
        archived.LOCK,
        old_comparison,
        fourth.LOCK,
        physical.CHECKPOINTS,
        audit,
    )
    plan = original | {
        "models": original["models"] | {ROLE: model},
        "matched_fourth_pins": {str(path): sha(path) for path in pins},
        "matched_fourth_archived_controls": [archived.BASE, archived.ROLE],
        "matched_fourth_scope": (
            "The already published margin-transport model alone, on original fourth prompts, shape, stop, "
            "strict criterion, seed and gate. The original larger two-row and projected model scores are "
            "archived, paired by each underlying task. The original registry remains intact. Neither these "
            "cases nor any outcome is used to fit or select."
        ),
    }
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
    with (WORK / "freeze.lease").open("a") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX)
        if LOCK.exists():
            if READ(LOCK) != plan:
                raise ValueError("The frozen margin-transport fourth replay contract changed")
        else:
            write_json(LOCK, plan)
    return plan, old


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("freeze", "run", "report"))
    cli.add_argument("--group", choices=native.GROUPS)
    args = cli.parse_args()
    plan, old = freeze()
    if args.stage == "run":
        if args.group is None:
            cli.error("Run requires an original wording")
        gpu = GPUS[args.group]
        lease = native.native.official.linear.WORK.parent / f"cuda{gpu}.lease"
        with (
            lease.open("a") as device,
            patch.multiple(native, REPORT=REPORT, WORK=WORK, LOCK=LOCK, ROWS=fourth.ROWS),
        ):
            fcntl.flock(device, fcntl.LOCK_EX | fcntl.LOCK_NB)
            native.run(plan, ROLE, args.group, gpu)
    elif args.stage == "report":
        reference = SimpleNamespace(
            REPORT=archived.REPORT, WORK=archived.WORK, LOCK=archived.LOCK, ROWS=fourth.ROWS
        )
        supplementary = (None, old, archived.REPORT, archived.WORK, archived.LOCK)
        with patch.multiple(
            paired, MODULES={"math": reference}, ROLE=ROLE, SMALL=archived.ROLE, BASE={"math": archived.BASE}
        ):
            paired.compare("math", old, plan, REPORT, WORK, LOCK, supplementary)
    else:
        print(LOCK, sha(LOCK), flush=True)


if __name__ == "__main__":
    main()
