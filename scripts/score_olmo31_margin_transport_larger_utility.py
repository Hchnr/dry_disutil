"""Run frozen common utility on the published 1.612% margin-transport checkpoint."""

import argparse
import fcntl
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from scripts import score_olmo31_projected_larger_utility as prior
from scripts.ifeval_run import sha, verify, write_json

ARTIFACT = prior.artifact
ROLE = "program_math_margin_transport_larger_compact"
DENSE_ROLE = "program_math_margin_transport"
METHOD = ARTIFACT.PROJECTED / "margin_transport"
MATERIAL = METHOD / DENSE_ROLE / "larger_transfer"
REPORT = MATERIAL / "original_utility"
WORK = ARTIFACT.WORK.with_name("margin_transport") / f"{DENSE_ROLE}_larger_transfer" / "original_utility"
LOCK = REPORT / "protocol.json"
ARCHIVED = REPORT / "against_archived_projection"
ARCHIVE = prior.REPORT
ARCHIVE_WORK = prior.WORK
ARCHIVE_ROLE = prior.ROLE
ARCHIVE_LOCK = prior.LOCK
PREVIOUS = prior.PREVIOUS
PAIR = prior.old
READ = prior.READ


def model_sources():
    audit = READ(MATERIAL / "physical_audit.json")
    parent = METHOD / DENSE_ROLE / "checkpoints.json"
    locked_pins = {Path(path): digest for path, digest in audit["pinned_receipts"].items()}
    if (
        locked_pins.get(ARTIFACT.LARGER) != ARTIFACT.PINS[ARTIFACT.LARGER]
        or locked_pins.get(ARTIFACT.DENSE) != ARTIFACT.PINS[ARTIFACT.DENSE]
        or parent not in locked_pins
    ):
        raise ValueError("Margin-transport export changed the frozen source or original larger parent")
    return SimpleNamespace(
        CHECKPOINTS=MATERIAL / "checkpoints.json",
        REPORT=MATERIAL,
        LOCK=METHOD / "method.json",
        CONSTRUCTION=METHOD / f"{DENSE_ROLE}.json",
        LARGER=ARTIFACT.LARGER,
        SOURCE=parent,
        PINS=locked_pins,
        registered=ARTIFACT.registered,
        PARAMETERS=ARTIFACT.PARAMETERS,
        REMOVED=ARTIFACT.REMOVED,
        MODEL=ARTIFACT.MODEL,
        KEY=ARTIFACT.KEY,
    )


def freeze_archived_projection(plan):
    before = READ(ARCHIVE_LOCK)
    scores_path = ARCHIVE / "scores.json"
    scores = READ(scores_path)
    verify(ARCHIVE_LOCK, scores["protocol_sha256"])
    candidate = plan["frozen_files"][ROLE]
    same_width = before["frozen_files"][ARCHIVE_ROLE]
    if (
        any(plan[key] != before[key] for key in prior.CONTRACT_KEYS)
        or plan["count"] != before["count"]
        or not all(
            candidate[name]["sha256"] == same_width[name]["sha256"]
            for name in ("config.json", "tokenizer.json")
        )
        or plan["secondary_same_topology_model_sha256"] != before["secondary_same_topology_model_sha256"]
        or scores["questions"] != 14_256
    ):
        raise ValueError("The archived projected scorer or physical body differs")
    archive_raw = {}
    for task in PREVIOUS.TASKS:
        folder = ARCHIVE_WORK / task / ARCHIVE_ROLE
        raw = folder / f"{task}.jsonl"
        verify(raw, scores["results"][task]["raw_sha256"])
        PREVIOUS.gate.checked_runs(before, ARCHIVE_WORK, ARCHIVE_ROLE, task)
        archive_raw[str(raw)] = sha(raw)
        archive_raw[str(folder / "collected.json")] = sha(folder / "collected.json")
    protocol = {
        "candidate_utility_protocol_sha256": sha(LOCK),
        "archived_projection_utility_protocol_sha256": sha(ARCHIVE_LOCK),
        "archived_projection_report_sha256": sha(scores_path),
        "archived_raw": archive_raw,
        "scorer_sha256": sha(Path(__file__)),
        "scope": "Additional paired comparison to the already scored projected head on the same frozen 1.612% body.",
    }
    ARCHIVED.mkdir(parents=True, exist_ok=True)
    out = ARCHIVED / "protocol.json"
    with (ARCHIVED / "protocol.lease").open("a") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX)
        if out.exists():
            if READ(out) != protocol:
                raise ValueError("An archived projection reference changed")
        else:
            write_json(out, protocol)
    return before


def compare(plan, before, archive, archive_lock, role, report):
    peer = SimpleNamespace(RESULT=archive, LOCK=archive_lock, trial=SimpleNamespace(ROLE=role))
    with patch.multiple(
        PAIR, transfer=SimpleNamespace(ROLE=ROLE), same_topology=peer, REPORT=report, RESULT=WORK, LOCK=LOCK
    ):
        PAIR.compare_same_topology(plan, before)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("freeze", "run", "report"))
    cli.add_argument("--cohort", choices=tuple(prior.COHORTS))
    cli.add_argument("--gpu", type=int, choices=(6, 7))
    args = cli.parse_args()
    with patch.multiple(prior, artifact=model_sources(), ROLE=ROLE, REPORT=REPORT, WORK=WORK, LOCK=LOCK):
        plan, before = prior.freeze()
    projected = freeze_archived_projection(plan)
    with patch.multiple(PREVIOUS, ROLE=ROLE, REPORT=REPORT, LOCK=LOCK, result_path=lambda _: WORK):
        if args.stage == "run":
            if (args.cohort, args.gpu) not in (("short", 6), ("long", 7)):
                cli.error("The short cohort is assigned to GPU 6 and the long cohort to GPU 7")
            PREVIOUS.run(plan, prior.COHORTS[args.cohort], f"cuda:{args.gpu}")
        elif args.stage == "report":
            PREVIOUS.report(plan)
        else:
            print(LOCK, sha(LOCK), plan["physical_model_sha256"], flush=True)
    if args.stage == "report":
        compare(plan, before, PAIR.RESULT, PAIR.LOCK, PAIR.transfer.ROLE, REPORT)
        compare(plan, projected, ARCHIVE_WORK, ARCHIVE_LOCK, ARCHIVE_ROLE, ARCHIVED)


if __name__ == "__main__":
    main()
