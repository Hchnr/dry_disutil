"""Replay original Code24 or fourth arithmetic on the frozen 5.098% head pair."""

import argparse
import fcntl
from pathlib import Path
from unittest.mock import patch

from scripts import eval_olmo31_compact_arithmetic_holdout as fourth
from scripts import eval_olmo31_native_math_holdout as native
from scripts import eval_olmo31_transport_validation as code
from scripts import export_olmo31_tail5098_head_pair as exports
from scripts.ifeval_run import sha, verify, write_json

ROOTS = {"code24": code, "fourth": fourth}
GROUPS = {"code24": code.GROUPS, "fourth": native.GROUPS}


def freeze(suite):
    original = ROOTS[suite]
    plan = original.freeze()
    construction = exports.freeze()
    verify(original.ROWS, construction[f"{suite}_rows_sha256"])
    registered = exports.READ(exports.RECEIPT)
    verify(exports.LOCK, registered["protocol_sha256"])
    models = {role: native.model_record(registered["models"][role]) for role in exports.ROLES}
    refs = [registered["models"][role] for role in exports.ROLES]
    if (
        models[exports.BASE]["metadata"] != models[exports.TARGET]["metadata"]
        or any(ref["parameters"] != exports.COUNT or not ref["native_cpu_reload"] for ref in refs)
        or any(
            model["metadata"]["tokenizer.json"] != construction["body"]["metadata"]["tokenizer.json"]
            for model in models.values()
        )
        or registered["pair_differing_rows"] != construction["expected_pair_differing_rows"]
    ):
        raise ValueError("The two independently portable tail5098 models differ in topology or tokenizer")
    report, work = exports.REPORT / suite, exports.WORK / suite
    lock = report / "protocol.json"
    frozen = plan | {
        "models": plan["models"] | models,
        "tail5098_pins": {
            str(p): sha(p) for p in (Path(__file__), original.LOCK, exports.LOCK, exports.RECEIPT)
        },
        "tail5098_baseline_role": exports.BASE,
        "tail5098_target_role": exports.TARGET,
        "tail5098_scope": "Evaluate only the already frozen full-head pair on the same 5.098% body. "
        "Identical historical panel, native B8 geometry, metrics and task bootstrap.",
    }
    report.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True, mode=0o700)
    with (work / "freeze.lease").open("a") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX)
        if lock.exists() and exports.READ(lock) != frozen:
            raise ValueError("An existing matched replay cannot be changed")
        if not lock.exists():
            write_json(lock, frozen)
    return frozen, report, work, lock


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("suite", choices=tuple(ROOTS))
    cli.add_argument("stage", choices=("freeze", "run", "report"))
    cli.add_argument("--role", choices=exports.ROLES)
    cli.add_argument("--group", choices=tuple(g for groups in GROUPS.values() for g in groups))
    cli.add_argument("--gpu", type=int, choices=(0, 1, 7))
    args = cli.parse_args()
    plan, report, work, lock = freeze(args.suite)
    if args.stage == "run":
        if args.role is None or args.gpu is None or args.group not in GROUPS[args.suite]:
            cli.error("Run requires one frozen role, wording and assigned GPU")
        if args.suite == "code24":
            with patch.multiple(code, REPORT=report, WORK=work, LOCK=lock):
                code.run(plan, args.role, args.group, args.gpu)
        else:
            lease_path = native.native.official.linear.WORK.parent / f"cuda{args.gpu}.lease"
            with (
                lease_path.open("a") as device,
                patch.multiple(native, REPORT=report, WORK=work, LOCK=lock, ROWS=fourth.ROWS),
            ):
                fcntl.flock(device, fcntl.LOCK_EX | fcntl.LOCK_NB)
                native.run(plan, args.role, args.group, args.gpu)
    elif args.stage == "report":
        if args.suite == "code24":
            with patch.multiple(
                code, REPORT=report, WORK=work, LOCK=lock, BASE=exports.BASE, SMALL=exports.BASE
            ):
                code.compare(plan, list(exports.ROLES))
        else:
            with patch.multiple(
                native, REPORT=report, WORK=work, LOCK=lock, ROWS=fourth.ROWS, BASE=exports.BASE
            ):
                native.compare(plan, (exports.TARGET,))
    else:
        print(lock, sha(lock), flush=True)


if __name__ == "__main__":
    main()
