"""Run the original utility gate on a language-admitted rare-output bundle."""

import argparse
from contextlib import ExitStack
import fcntl
from pathlib import Path
from unittest.mock import patch

import olmo32b_rare_output_anchors as anchored
import olmo32b_rare_output_grouped as grouped
import olmo32b_rare_output_mass as artifact
import olmo32b_rare_output_witnesses as witnesses
import open_olmo32b_rare_output as portable
import score_olmo32b_vocab_branch_general as general
import torch


def run(role, devices):
    branch = next(item for item in (grouped, witnesses, anchored, artifact) if role in item.ROLES)
    restore = portable if branch is artifact else anchored
    home = branch.REPORT / role
    bundle = branch.OUT / role
    admission, holdout = (home / name for name in ("admission.json", "holdout.json"))
    if (not artifact.base.read(admission)["admitted"]
            or not all(row["passes_2pct"] for row in artifact.base.read(holdout).values())):
        raise ValueError("The candidate must first meet all original language gates")
    report = home / "original_utility"
    report.mkdir(parents=True, exist_ok=True)
    sources = {admission, holdout, bundle / artifact.accepted.MANIFEST, Path(__file__), Path(restore.__file__)}
    if branch is grouped:
        sources.add(Path(grouped.__file__))
    hashes = {str(path): artifact.shared.sha256(path) for path in sources}
    receipt = report / "language_admission.json"
    if receipt.exists() and artifact.base.read(receipt) != hashes:
        raise ValueError("Qualification inputs changed between runs")
    artifact.shared.save(receipt, hashes)
    with ExitStack() as patches:
        if branch is grouped:
            patches.enter_context(patch.object(anchored, "AnchoredReadout", grouped.LocalReadout))
        patches.enter_context(patch.multiple(general, REPORT=report, RAW=bundle / "utility_raw", FOLDER=bundle,
                                             ROLE="rare_output_" + role, load_bundle=restore.load))
        general.run(devices)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--role", choices=artifact.ROLES + anchored.ROLES + witnesses.ROLES + grouped.ROLES,
                     required=True)
    cli.add_argument("--devices", type=int, nargs=2, default=(0, 2))
    args = cli.parse_args()
    if len(set(args.devices)) != 2:
        cli.error("Two distinct device indices are required")
    devices = [torch.device(f"cuda:{gpu}") for gpu in args.devices]
    with ExitStack() as locks:
        for gpu in sorted(args.devices):
            f = locks.enter_context((artifact.base.ROOT.parent / f"cuda{gpu}.lease").open("r+"))
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        torch.cuda.set_device(devices[0])
        torch.set_float32_matmul_precision("highest")
        run(args.role, devices)
