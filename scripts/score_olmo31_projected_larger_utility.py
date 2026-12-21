"""Evaluate the fixed 1.612% projected artifact on original native common utility."""

import argparse
import fcntl
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from scripts import export_olmo31_projected_axes_larger_transfer as artifact
from scripts import score_olmo31_projected_math_axes_utility as small
from scripts import score_olmo31_role_readout_fit_first_margin_utility as old
from scripts.ifeval_run import sha, verify, write_json

ROLE = artifact.ROLE
REPORT = artifact.REPORT / "original_utility"
WORK = artifact.WORK / "original_utility"
LOCK = REPORT / "protocol.json"
PREVIOUS = small.scorer.REUSE
COHORTS = small.scorer.COHORTS
READ = artifact.read
CONTRACT_KEYS = ("datasets", "scorer", "settings", "gate", "reference_outputs")
FILES = ("config.json", "tokenizer.json", "mapping.json", artifact.MODEL)


def freeze():
    receipt = READ(artifact.CHECKPOINTS)
    audit_path = artifact.REPORT / "physical_audit.json"
    verify(audit_path, receipt["physical_audit_sha256"])
    verify(artifact.LOCK, receipt["protocol_sha256"])
    verify(artifact.CONSTRUCTION, receipt["construction_sha256"])
    verify(artifact.LARGER, artifact.PINS[artifact.LARGER])
    verify(artifact.SOURCE, artifact.PINS[artifact.SOURCE])
    material, model = READ(audit_path), receipt["models"][ROLE]
    baseline, _, _ = artifact.registered(artifact.LARGER)
    old_role = old.transfer.ROLE
    comparison = READ(old.LOCK)
    old_score_path = old.REPORT / "scores.json"
    scores = READ(old_score_path)
    verify(old.LOCK, scores["protocol_sha256"])
    original = PREVIOUS.freeze()
    root = Path(model["path"])
    files = {
        name: {"path": str(root / name), "sha256": material["model_and_tokenizer_files"][name]["sha256"]}
        for name in FILES
    }
    old_files = comparison["frozen_files"][old_role]
    verify(old_files["mapping.json"]["path"], old_files["mapping.json"]["sha256"])
    old_mapping = READ(old_files["mapping.json"]["path"])
    new_mapping = READ(files["mapping.json"]["path"])
    if (
        model["path"] != material["checkpoint"]
        or model["parameters"] != material["physical_parameters"]
        or model["parameters"] != baseline["parameters"]
        or model["parameters"] != comparison["count"]
        or model["parameters"] != artifact.PARAMETERS
        or model["shards"] != {artifact.MODEL: material["model_sha256"]}
        or material["physical_parameters_removed"] != artifact.REMOVED
        or material["changed_keys"] != [artifact.KEY]
        or not material["standalone"]
        or not material["native_cpu_reload"]
        or old_files[artifact.MODEL]["sha256"] != baseline["shards"][artifact.MODEL]
        or old_files[artifact.MODEL]["path"] != str(Path(baseline["path"]) / artifact.MODEL)
        or any(files[key]["sha256"] != old_files[key]["sha256"] for key in ("config.json", "tokenizer.json"))
        or new_mapping["layers"] != old_mapping["layers"]
        or files["tokenizer.json"]["sha256"]
        != original["frozen_files"][PREVIOUS.ROLE]["tokenizer.json"]["sha256"]
        or any(comparison[key] != original[key] for key in CONTRACT_KEYS)
    ):
        raise ValueError("The checkpoint, archived same-topology model, or shared utility protocol differs")
    for name in FILES[:-1]:
        verify(files[name]["path"], files[name]["sha256"])
    secondary_outputs = {}
    for task in PREVIOUS.TASKS:
        folder = old.RESULT / task / old_role
        raw = folder / f"{task}.jsonl"
        verify(raw, scores["results"][task]["raw_sha256"])
        PREVIOUS.gate.checked_runs(comparison, old.RESULT, old_role, task)
        secondary_outputs[str(raw)] = sha(raw)
        secondary_outputs[str(folder / "collected.json")] = sha(folder / "collected.json")
    source_paths = (
        Path(__file__),
        Path(small.__file__),
        Path(PREVIOUS.__file__),
        Path(old.__file__),
        PREVIOUS.LOCK,
        old.LOCK,
        old_score_path,
        artifact.CHECKPOINTS,
        audit_path,
        artifact.LARGER,
        artifact.SOURCE,
    )
    volume = root / artifact.MODEL
    mark = PREVIOUS.identity(volume)
    fixed = {key: original[key] for key in CONTRACT_KEYS} | {
        "count": model["parameters"],
        "model_paths": {ROLE: str(root)},
        "frozen_files": {ROLE: files},
        "physical_model_sha256": material["model_sha256"],
        "shard_file_identity_at_sha_verification": mark,
        "sources": {str(path): sha(path) for path in source_paths},
        "secondary_same_topology_role": old_role,
        "secondary_same_topology_model_sha256": baseline["shards"][artifact.MODEL],
        "secondary_reference_outputs": secondary_outputs,
        "cohorts": {name: list(tasks) for name, tasks in COHORTS.items()},
        "scope": (
            "Fixed 1.612% projected BF16 model, original 14,256 PIQA, ARC-Easy and HellaSwag full-choice "
            "scoring. The original common base defines the main gate. The exact prior 1.612% two-row "
            "model is paired secondarily using its archived predictions. No fitting or selection."
        ),
    }
    REPORT.mkdir(parents=True, exist_ok=True)
    with (REPORT / "protocol.lease").open("a") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX)
        if LOCK.exists():
            if READ(LOCK) != fixed:
                raise ValueError("An immutable utility source or setting changed")
        else:
            verify(volume, material["model_sha256"])
            if PREVIOUS.identity(volume) != mark:
                raise ValueError("The larger projected checkpoint changed during verification")
            write_json(LOCK, fixed)
    return fixed, comparison


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("freeze", "run", "report"))
    cli.add_argument("--cohort", choices=tuple(COHORTS))
    cli.add_argument("--gpu", type=int, choices=(0, 1))
    args = cli.parse_args()
    plan, before = freeze()
    with patch.multiple(PREVIOUS, ROLE=ROLE, REPORT=REPORT, LOCK=LOCK, result_path=lambda _: WORK):
        if args.stage == "run":
            if args.cohort is None or args.gpu is None:
                cli.error("Run requires a frozen cohort and assigned GPU")
            PREVIOUS.run(plan, COHORTS[args.cohort], f"cuda:{args.gpu}")
        elif args.stage == "report":
            PREVIOUS.report(plan)
        else:
            print(LOCK, sha(LOCK), plan["physical_model_sha256"], flush=True)
    if args.stage == "report":
        peer = SimpleNamespace(RESULT=old.RESULT, LOCK=old.LOCK, trial=old.transfer)
        with patch.multiple(
            old,
            transfer=SimpleNamespace(ROLE=ROLE),
            same_topology=peer,
            REPORT=REPORT,
            RESULT=WORK,
            LOCK=LOCK,
        ):
            old.compare_same_topology(plan, before)


if __name__ == "__main__":
    main()
