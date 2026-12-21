"""Admit and compare a development-only action repair with an attention-KL guard."""

import argparse
from pathlib import Path
from unittest.mock import patch

from scripts import eval_olmo31_tail5098_qk_repair as primary
from scripts import eval_olmo31_tail5098_qk_three_arms as common
from scripts.ifeval_run import sha, verify

ROOT = primary.REPORT / "guarded"
WORK = primary.WORK / ROOT.name
LOCK = ROOT / "protocol.json"
ROLE, KEY = "guarded_5098", "tail_qk_guarded_exchange"
RECEIPT = common.SOURCE / "plane_exchange/guarded/checkpoints.json"
THREE_SHA = "4774b7c2f5fedb6530ba711409699d684854a32776983ab02d4f094bf2efb74a"
PAIRS = tuple((ROLE, r) for r in (*primary.REFERENCES, *common.ROLES))
READ = primary.READ
OVERRIDES = {
    "REPORT": ROOT,
    "WORK": WORK,
    "LOCK": LOCK,
    "SOURCE_FILES": {ROLE: RECEIPT},
    "SOURCE_KEYS": {ROLE: KEY},
}


def freeze():
    plan = primary.freeze()
    verify(common.LOCK, THREE_SHA)
    registration = {
        "parent_protocol_sha256": common.PARENT_SHA,
        "preexisting_three_arm_protocol_sha256": THREE_SHA,
        "scorer_sha256": sha(Path(__file__)),
        "reserved_checkpoint_receipt": str(RECEIPT),
        "reserved_checkpoint_key": KEY,
        "role": ROLE,
        "per_arm_joint_rope_plane_swaps": 256,
        "pairs": [list(pair) for pair in PAIRS],
        "scope": "Diagnostic fourth arm, based on archived development probes only. Action objective within "
        "the fixed per-head feasibility rule that preserves at least half the local-KL improvement on each "
        "development domain, falling back to the exact KL choice when needed. Preserve the original "
        "Code24 and fifth B8 holdouts and the 5.098 exact budget. Compare first against fixed same-head "
        "5.098/1.612 references. The three existing repair arms are optional paired diagnostics. Fifth "
        "retention uses the original -5 pp lower confidence endpoint relative to 1.612.",
    }
    WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
    primary.factorial.write_once(LOCK, registration)
    return plan


def collect(plan, suite, include_new, with_three):
    ids, book, packets = common.collect(plan, suite, include_new=with_three)
    if include_new:
        with patch.multiple(common, **OVERRIDES):
            common.enrolled(ROLE, suite)
            frozen, report, work, lock = common.local(suite)
        book[ROLE] = {}
        for group in primary.GROUPS[suite]:
            data, evidence = primary.factorial.archived.load_group(
                "code24" if suite == "code24" else "fourth",
                ROLE,
                group,
                frozen,
                report,
                work,
                lock,
                primary.SUITES[suite],
            )
            book[ROLE][group] = data
            packets.update(evidence)
    return ids, book, packets


def report(plan, with_three):
    def fixed_collect(source_plan, suite, include_new):
        return collect(source_plan, suite, include_new, with_three)

    with patch.multiple(primary, collect=fixed_collect, CONTRASTS=PAIRS, ARMS=(ROLE,)):
        panels = {suite: primary.summarize(plan, suite, True) for suite in primary.SUITES}
    output = {
        "protocol_sha256": sha(LOCK),
        "guarded_registration_sha256": sha(ROOT / f"{ROLE}.json"),
        "includes_existing_three_arm_diagnostics": with_three,
        "panels": panels,
    }
    path = ROOT / ("comparison_with_three.json" if with_three else "comparison.json")
    primary.factorial.write_once(path, output)
    print(path, sha(path), flush=True)
    for suite, record in panels.items():
        print(suite, {r: row["strict"] for r, row in record["counts"].items()}, record["paired"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="stage", required=True)
    sub.add_parser("freeze")
    bind = sub.add_parser("register")
    bind.add_argument("sha256")
    evaluate = sub.add_parser("run")
    evaluate.add_argument("suite", choices=tuple(primary.SUITES))
    evaluate.add_argument(
        "group", choices=tuple(group for groups in primary.GROUPS.values() for group in groups)
    )
    evaluate.add_argument("--gpu", required=True, type=int)
    analysis = sub.add_parser("report")
    analysis.add_argument("--with-three", action="store_true")
    args = cli.parse_args()
    plan = freeze()
    if args.stage == "report":
        report(plan, args.with_three)
    elif args.stage == "freeze":
        print(LOCK, sha(LOCK), flush=True)
    else:
        with patch.multiple(common, **OVERRIDES):
            if args.stage == "register":
                common.register(plan, ROLE, args.sha256)
            else:
                if args.group not in primary.GROUPS[args.suite]:
                    cli.error("Use an original wording from the given frozen bank")
                common.enrolled(ROLE, args.suite)
                common.run(args.suite, ROLE, args.group, args.gpu)
