"""Evaluate the frozen 0.466% program-body overlay on the original common-base choices."""

import argparse
import fcntl
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from scripts import olmo31_program_margin_compact as candidate
from scripts import score_olmo31_role_readout_fit_first_margin_utility as pair
from scripts import score_olmo31_static_body_compact_utility as old
from scripts.ifeval_run import sha, verify, write_json


ROLE, READ = candidate.ROLE, candidate.READ
REPORT, RESULT = candidate.REPORT / "original_utility", candidate.WORK / "original_utility"
LOCK, ASSIGNMENT, previous = REPORT / "protocol.json", pair.ASSIGNMENT, pair.previous
PHYSICAL, OLD_SCORES = candidate.REPORT / "physical_audit.json", old.REPORT / "scores.json"


def freeze():
    physical, receipt = READ(PHYSICAL), READ(candidate.RECEIPT)
    verify(candidate.LOCK, physical["protocol_sha256"])
    verify(candidate.LOCK, receipt["protocol_sha256"])
    record = receipt["models"][ROLE]
    verify(PHYSICAL, record["physical_audit_sha256"])
    if (record["path"] != physical["checkpoint"] or record["parameters"] != physical["physical_parameters"]
            or record["shards"] != {"model.safetensors": physical["model_sha256"]}
            or physical["physical_parameters_removed"] != 34_013_184 or not physical["standalone"]):
        raise ValueError("The approved standalone 0.466% program-body artifact changed")
    original = previous.freeze()
    control, older = READ(old.LOCK), READ(OLD_SCORES)
    verify(old.LOCK, older["protocol_sha256"])
    if any(control[key] != original[key] for key in ("gate", "datasets", "scorer", "settings")):
        raise ValueError("The frozen same-topology control used different common choices or settings")
    root = Path(record["path"])
    names = ("config.json", "tokenizer.json", "mapping.json", "model.safetensors")
    files = {k: {"path": str(root / k), "sha256": physical["model_and_tokenizer_files"][k]["sha256"]} for k in names}
    if (files["tokenizer.json"]["sha256"] != original["frozen_files"][previous.ROLE]["tokenizer.json"]["sha256"]
            or files["config.json"]["sha256"] != control["frozen_files"][old.ROLE]["config.json"]["sha256"]
            or record["parameters"] != control["count"]):
        raise ValueError("The new program head changed tokenizer or old compact topology")
    for name in names[:-1]:
        verify(files[name]["path"], files[name]["sha256"])
    refs = (Path(__file__), Path(pair.__file__), Path(previous.__file__), previous.LOCK, candidate.LOCK,
            candidate.RECEIPT, PHYSICAL, old.LOCK, OLD_SCORES)
    archived = {}
    for task in previous.TASKS:
        folder = old.RESULT / task / old.ROLE
        proof = older["results"][task]["raw_sha256"]
        verify(folder / f"{task}.jsonl", proof)
        previous.gate.checked_runs(control, old.RESULT, old.ROLE, task)
        archived[str(folder / f"{task}.jsonl")] = proof
        archived[str(folder / "collected.json")] = sha(folder / "collected.json")
    REPORT.mkdir(parents=True, exist_ok=True)
    volume = root / "model.safetensors"
    marks = previous.identity(volume)
    plan = {k: original[k] for k in ("datasets", "scorer", "settings", "gate", "reference_outputs")}
    plan |= {"count": record["parameters"], "model_paths": {ROLE: str(root)}, "frozen_files": {ROLE: files},
             "physical_model_sha256": record["shards"]["model.safetensors"],
             "whole_dense_program_head_sha256": physical["whole_dense_program_head_sha256"],
             "shard_file_identity_at_sha_verification": marks, "sources": {str(f): sha(f) for f in refs},
             "frozen_prior_static25_predictions": archived, "device_tasks": ASSIGNMENT,
             "scope": "One previously frozen program-body compact check. Native BF16 full-choice PIQA, ARC-Easy and "
                      "HellaSwag gate against the original common base. Use the published prior 25-row compact as "
                      "a same-Q/K-topology secondary comparator. Its readout differs from the immediate parent; "
                      "the comparison measures the overall readout difference from the archived utility reference."}
    with (REPORT / "protocol.lease").open("a") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX)
        if LOCK.exists():
            if READ(LOCK) != plan:
                raise ValueError("The frozen single-checkpoint utility comparison changed")
        else:
            verify(volume, plan["physical_model_sha256"])
            if previous.identity(volume) != marks:
                raise ValueError("Checkpoint changed while verifying the immutable shard")
            write_json(LOCK, plan)
    return plan, control


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("freeze", "run", "report"))
    cli.add_argument("--device", choices=tuple(ASSIGNMENT), default="cuda:0")
    args = cli.parse_args()
    plan, control = freeze()
    with patch.multiple(previous, ROLE=ROLE, REPORT=REPORT, LOCK=LOCK, result_path=lambda _: RESULT):
        if args.stage == "run":
            previous.run(plan, ASSIGNMENT[args.device], args.device)
        elif args.stage == "report":
            previous.report(plan)
        else:
            print(sha(LOCK), plan["physical_model_sha256"], flush=True)
    if args.stage == "report":
        peer = SimpleNamespace(RESULT=old.RESULT, LOCK=old.LOCK, trial=SimpleNamespace(ROLE=old.ROLE))
        with patch.multiple(pair, transfer=candidate, same_topology=peer, REPORT=REPORT, RESULT=RESULT, LOCK=LOCK):
            pair.compare_same_topology(plan, control)
