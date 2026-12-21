"""Run the original common quality gate for both frozen rounded-uniform arms."""

import argparse
from pathlib import Path
from unittest.mock import patch

from scripts import score_olmo31_reciprocal_utility as scorer
from scripts.ifeval_run import sha, verify, write_json

PARENT = scorer.REPORT.parent / "late_uniform_donor" / "boundary_rounding"
FORMAL = PARENT / "formal" / "protocol.json"
ORIGINAL = scorer.LOCK
ROLES = ("uniform_donor", "uniform_reciprocal")


def freeze(role, output):
    lock = output / "protocol.json"
    if lock.is_file():
        protocol = scorer.read(lock)
        for section in ("sources", "reference_outputs"):
            for file, mark in protocol[section].items():
                verify(Path(file), mark)
        return protocol
    original, formal = scorer.read(ORIGINAL), scorer.read(FORMAL)
    receipt = PARENT / f"{role}.json"
    child = scorer.read(receipt)
    registered = formal["candidates"][role]
    verify(receipt, registered["receipt_sha256"])
    model = Path(registered["path"])
    if (child["path"] != str(model) or child["weights_sha256"] != registered["weights_sha256"]
            or child["native_config_sha256"] != registered["config_sha256"]
            or child["parameters"] != original["count"] or child["parameters"] != formal["parameters"]
            or child["all_native_tensors_reloaded"] != 355
            or sum(original["datasets"][task]["documents"] for task in scorer.TASKS) != 14256):
        raise ValueError("The original gate or formal candidate provenance changed")
    verify(model / "model.safetensors", child["weights_sha256"])
    sources = original["sources"] | formal["sources"]
    for file, mark in (sources | original["reference_outputs"]).items():
        verify(Path(file), mark)
    files = {}
    for name, mark in (("config.json", child["native_config_sha256"]), ("tokenizer.json", child["tokenizer_sha256"])):
        file = model / name
        verify(file, mark)
        files[name] = {"path": str(file), "sha256": mark}
    sources.update({str(file): sha(file) for file in (Path(__file__), Path(scorer.__file__), ORIGINAL, FORMAL, receipt)})
    protocol = {
        **{key: original[key] for key in ("datasets", "scorer", "settings", "gate", "reference_outputs")},
        "model_paths": {role: str(model)}, "frozen_files": {role: files}, "count": child["parameters"],
        "sources": sources, "checkpoint_sha256": child["weights_sha256"],
        "scope": "Original PIQA, ARC-Easy and HellaSwag against immutable public base and Code3.1. The paired native "
                 "formal specialty uses the same weights. The gate is frozen before specialty scores are available.",
    }
    output.mkdir(parents=True, exist_ok=True)
    write_json(lock, protocol)
    return protocol


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "evaluate", "report"))
    parser.add_argument("--role", choices=ROLES, required=True)
    parser.add_argument("--tasks", nargs="+", choices=scorer.TASKS, default=scorer.TASKS)
    parser.add_argument("--device", default="cuda:1")
    args = parser.parse_args()
    report = PARENT / "formal" / "common" / args.role
    result = Path(scorer.read(PARENT / f"{args.role}.json")["path"]).parent / "common_scores" / args.role
    with patch.multiple(scorer, freeze=lambda: freeze(args.role, report), ROLE=args.role,
                        REPORT=report, LOCK=report / "protocol.json", RESULT=result):
        if args.action == "freeze":
            scorer.freeze()
        elif args.action == "evaluate":
            scorer.evaluate(args.tasks, args.device)
        else:
            scorer.report()
