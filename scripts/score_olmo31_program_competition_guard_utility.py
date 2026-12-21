"""Freeze and evaluate the one weighted compact program competition checkpoint."""

import argparse
import fcntl
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from scripts import score_olmo31_program_body_compact_utility as existing
from scripts.ifeval_run import sha, verify, write_json

ROLE = "program_competition_guard_compact"
DENSE_ROLE = "program_competition_guard"
STUDY = Path("reports/delta_geometry/olmo31_verified_stub_branch/readout/competition_guard")
ARTIFACT = STUDY / DENSE_ROLE
REPORT = ARTIFACT / "original_utility"
RESULT = (
    Path("/tmp/dry_disutil_20261218/olmo31_verified_stub_branch/readout/competition_guard")
    / DENSE_ROLE
    / "original_utility"
)
LOCK = REPORT / "protocol.json"
COHORTS = {"short": ("piqa", "arc_easy"), "long": ("hellaswag",)}
READ, REUSE, PAIR = existing.READ, existing.previous, existing.pair


def freeze():
    artifact_protocol, artifact_receipt = STUDY / "protocol.json", ARTIFACT / "checkpoints.json"
    physical_file, trial = ARTIFACT / "physical_audit.json", STUDY / f"{DENSE_ROLE}.json"
    receipt, material, selection = READ(artifact_receipt), READ(physical_file), READ(trial)
    for proof in (receipt, material, selection):
        verify(artifact_protocol, proof["protocol_sha256"])
    verify(trial, receipt["construction_sha256"])
    if not selection["admitted"] or selection["role"] != DENSE_ROLE:
        raise ValueError("The registered weighted solution was never admitted")
    model = receipt["models"][ROLE]
    root = Path(model["path"])
    if (
        material["checkpoint"] != model["path"]
        or material["physical_parameters"] != model["parameters"]
        or model["shards"] != {"model.safetensors": material["model_sha256"]}
        or material["changed_tensor"] != "lm_head.weight"
        or material["physical_parameters_removed"] != 34_013_184
        or not material["standalone"]
    ):
        raise ValueError("The exact independent weighted 0.466061% compact artifact changed")
    original = REUSE.freeze()
    control = READ(existing.LOCK)
    old_scores_file = existing.REPORT / "scores.json"
    scored = READ(old_scores_file)
    verify(existing.LOCK, scored["protocol_sha256"])
    if any(
        control[key] != original[key]
        for key in ("datasets", "scorer", "settings", "gate", "reference_outputs")
    ):
        raise ValueError("The measured same-topology program-body control used another evaluation contract")
    names = ("config.json", "tokenizer.json", "mapping.json", "model.safetensors")
    listed = material["model_and_tokenizer_files"]
    files = {name: {"path": str(root / name), "sha256": listed[name]["sha256"]} for name in names}
    if (
        any(
            files[key]["sha256"] != control["frozen_files"][existing.ROLE][key]["sha256"]
            for key in ("config.json", "tokenizer.json")
        )
        or model["parameters"] != control["count"]
        or files["tokenizer.json"]["sha256"]
        != original["frozen_files"][REUSE.ROLE]["tokenizer.json"]["sha256"]
    ):
        raise ValueError("The weighted model and published program body have different topology or tokenizer")
    for name in names[:-1]:
        verify(files[name]["path"], files[name]["sha256"])
    refs = (
        Path(__file__),
        Path(existing.__file__),
        Path(PAIR.__file__),
        Path(REUSE.__file__),
        REUSE.LOCK,
        artifact_protocol,
        artifact_receipt,
        physical_file,
        trial,
        existing.LOCK,
        old_scores_file,
    )
    archived = {}
    for task in REUSE.TASKS:
        base = existing.RESULT / task / existing.ROLE
        expected = scored["results"][task]["raw_sha256"]
        verify(base / f"{task}.jsonl", expected)
        REUSE.gate.checked_runs(control, existing.RESULT, existing.ROLE, task)
        archived[str(base / f"{task}.jsonl")] = expected
        archived[str(base / "collected.json")] = sha(base / "collected.json")

    REPORT.mkdir(parents=True, exist_ok=True)
    volume = root / names[-1]
    identity = REUSE.identity(volume)
    plan = {key: original[key] for key in ("datasets", "scorer", "settings", "gate", "reference_outputs")}
    plan |= {
        "count": model["parameters"],
        "model_paths": {ROLE: str(root)},
        "frozen_files": {ROLE: files},
        "physical_model_sha256": material["model_sha256"],
        "whole_dense_weighted_head_sha256": receipt["identical_full_head_sha256"],
        "shard_file_identity_at_sha_verification": identity,
        "sources": {str(path): sha(path) for path in refs},
        "secondary_same_topology_role": existing.ROLE,
        "secondary_reference_outputs": archived,
        "cohorts": {name: list(tasks) for name, tasks in COHORTS.items()},
        "scope": (
            "Original common-base full-choice BF16 evaluation on PIQA, ARC-Easy and HellaSwag, 14,256 questions. "
            "Only the frozen weighted compact checkpoint is run. The previously scored program_body_compact of "
            "identical Q/K topology is a separately reported secondary comparator."
        ),
    }
    with (REPORT / "protocol.lease").open("a") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX)
        if LOCK.exists():
            if READ(LOCK) != plan:
                raise ValueError("An immutable utility source or scoring setting changed")
        else:
            verify(volume, plan["physical_model_sha256"])
            if REUSE.identity(volume) != identity:
                raise ValueError("The weighted compact shard changed while verified")
            write_json(LOCK, plan)
    return plan, control


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="stage", required=True)
    sub.add_parser("freeze")
    sub.add_parser("report")
    run = sub.add_parser("run")
    run.add_argument("--cohort", choices=tuple(COHORTS), required=True)
    run.add_argument("--gpu", type=int, choices=range(8), required=True)
    args = cli.parse_args()
    plan, control = freeze()
    with patch.multiple(REUSE, ROLE=ROLE, REPORT=REPORT, LOCK=LOCK, result_path=lambda _: RESULT):
        if args.stage == "run":
            REUSE.run(plan, COHORTS[args.cohort], f"cuda:{args.gpu}")
        elif args.stage == "report":
            REUSE.report(plan)
        else:
            print(sha(LOCK), plan["physical_model_sha256"], flush=True)
    if args.stage == "report":
        peer = SimpleNamespace(
            RESULT=existing.RESULT, LOCK=existing.LOCK, trial=SimpleNamespace(ROLE=existing.ROLE)
        )
        with patch.multiple(
            PAIR,
            transfer=SimpleNamespace(ROLE=ROLE),
            same_topology=peer,
            REPORT=REPORT,
            RESULT=RESULT,
            LOCK=LOCK,
        ):
            PAIR.compare_same_topology(plan, control)


if __name__ == "__main__":
    main()
