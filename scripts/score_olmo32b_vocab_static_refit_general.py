"""Run the original 32B utility evaluation for the now dev-admitted static refit."""

import argparse
from contextlib import ExitStack
import fcntl
from pathlib import Path
from unittest.mock import patch

import olmo32b_vocab_context_metric as experiment
import score_olmo32b_vocab_branch_general as existing
import torch

ROLE = "static_refit"
REPORT = experiment.REPORT / ROLE / "original_utility"
BUNDLE = experiment.OUT / ROLE


def run(devices):
    scores = experiment.REPORT / ROLE / "development.json"
    candidate = experiment.REPORT / ROLE / "fresh_c4.jsonl"
    teacher = experiment.REPORT / "teacher" / "fresh_c4.jsonl"
    development = experiment.base.read(scores)
    fresh = experiment.shared.compare(teacher, candidate)
    if not all(x["passes_2pct"] for x in development.values()) or fresh["paired_ratio_95ci"][1] > 1.02:
        raise ValueError("The checkpoint did not pass its frozen development and clean C4 gate")
    evidence = (Path(__file__), scores, candidate, teacher, BUNDLE / experiment.MANIFEST)
    experiment.shared.save(REPORT / "development_admission.json", {
        "source_sha256": {str(path): experiment.shared.sha256(path) for path in evidence},
        "development": development, "clean_C4": fresh})
    with patch.object(experiment.multi, "ROLE", ROLE), ExitStack() as overrides:
        replacements = {"REPORT": REPORT, "RAW": experiment.OUT / ROLE / "original_utility_rows",
                        "FOLDER": BUNDLE, "ROLE": "vocab_four_anchor_static_refit", "load_bundle": experiment.multi.load_multi}
        for name, value in replacements.items():
            overrides.enter_context(patch.object(existing, name, value))
        existing.run(devices)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--devices", nargs=2, default=("cuda:3", "cuda:7"))
    args = parser.parse_args()
    devices = [torch.device(d) for d in args.devices]
    REPORT.mkdir(parents=True, exist_ok=True)
    with ExitStack() as locks:
        for i in sorted(d.index for d in devices):
            lease = locks.enter_context((experiment.base.ROOT.parent / f"cuda{i}.lease").open("r+"))
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        torch.cuda.set_device(devices[0])
        torch.set_float32_matmul_precision("highest")
        run(devices)
