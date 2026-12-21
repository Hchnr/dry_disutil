"""Apply the original 14,256-question utility gate to the transferred TF-OPD child."""

import argparse
from pathlib import Path
from unittest.mock import patch

from scripts import bench_olmo31_reciprocal_tf_opd_transfer as transfer
from scripts import score_olmo31_reciprocal_utility as original
from scripts.ifeval_run import sha, verify, write_json

REPORT = transfer.ROOT / "utility"
RESULT = transfer.RUN / "reciprocal_utility"
LOCK = REPORT / "protocol.json"
ROLE = transfer.ROLE
ORIGINAL_LOCK = original.LOCK
read = original.read


def freeze():
    if LOCK.exists():
        plan = read(LOCK)
        for section in ("sources", "reference_outputs"):
            for file, digest in plan[section].items():
                verify(Path(file), digest)
        return plan

    child = read(transfer.RECEIPT)
    design = read(transfer.SPEC)
    before = read(transfer.reference.RECEIPT)
    source = transfer.reference.ROOT / "tf_opd.json"
    verify(transfer.SPEC, child["design_sha256"])
    verify(source, before["source_receipt_sha256"])
    for file, digest in design["files"].items():
        verify(Path(file), digest)
    model = Path(child["path"])
    if (model != transfer.MODEL or child["parent_sha256"] != before["weights_sha256"]
            or design["weights"] != before["weights_sha256"]
            or child["config_sha256"] != before["config_sha256"]
            or child["parameters"] != 7_298_011_136 or child["parameters"] != before["parameters"]
            or child["native_tensors_audited"] != 355 or not child["total_changed_gain_elements"]
            or any(child[key] for key in ("new_fit_input", "new_forwards", "new_backwards"))):
        raise ValueError("The registered TF-OPD reciprocal child provenance changed")
    verify(model / "model.safetensors", child["weights_sha256"])

    previous = read(ORIGINAL_LOCK)
    for section in ("sources", "reference_outputs"):
        for file, digest in previous[section].items():
            verify(Path(file), digest)
    if previous["count"] != child["parameters"] or sum(previous["datasets"][t]["documents"] for t in original.TASKS) != 14256:
        raise ValueError("The original stock-size utility scope changed")
    for task, item in previous["datasets"].items():
        verify(Path(item["file"]["path"]), item["file"]["sha256"])
    verify(model / "config.json", child["config_sha256"])
    verify(model / "tokenizer.json", before["tokenizer_sha256"])
    candidate_files = {
        name: {"path": str(model / name), "sha256": sha(model / name)}
        for name in ("config.json", "tokenizer.json", "source.json", "mapping.json")
        if (model / name).exists()
    }
    evidence = (Path(__file__), Path(transfer.__file__), transfer.SPEC, transfer.RECEIPT,
                transfer.reference.LOCK, transfer.reference.RECEIPT, source, ORIGINAL_LOCK, Path(original.__file__),
                *(Path(p) for p in previous["sources"]))
    plan = {
        **{key: previous[key] for key in ("datasets", "scorer", "settings", "gate", "reference_outputs")},
        "model_paths": {ROLE: str(model)},
        "frozen_files": {ROLE: candidate_files},
        "checkpoint_sha256": child["weights_sha256"],
        "parent_checkpoint_sha256": before["weights_sha256"],
        "count": child["parameters"],
        "sources": {str(file): sha(file) for file in sorted(set(evidence))},
        "scope": "Original 14,256 PIQA, ARC-Easy and HellaSwag records using the same immutable public-base "
                 "and Code3.1 controls and exact scorer. New model is the BF16 reciprocal operator port onto "
                 "the independently constructed ten-trajectory TF-OPD checkpoint. No specialty score is "
                 "used to select the child, change the utility scope, or adapt candidate weights.",
    }
    REPORT.mkdir(parents=True, exist_ok=True)
    write_json(LOCK, plan)
    print("frozen transferred original utility", sha(LOCK), child["weights_sha256"], flush=True)
    return plan


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("freeze", "run", "report"))
    parser.add_argument("--tasks", nargs="+", choices=original.TASKS, default=original.TASKS)
    parser.add_argument("--device", default="cuda:4")
    args = parser.parse_args()
    with patch.multiple(original, freeze=freeze, REPORT=REPORT, RESULT=RESULT, LOCK=LOCK, ROLE=ROLE):
        if args.stage == "run":
            original.evaluate(args.tasks, args.device)
        else:
            {"freeze": freeze, "report": original.report}[args.stage]()
