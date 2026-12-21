"""Test the frozen two-pass BF16 feedback on all held-out native forks."""

import argparse
from pathlib import Path
from unittest.mock import patch

import torch

from scripts import audit_olmo31_history_projected_down as original
from scripts import audit_olmo31_projected_history_rounding as rounding
from scripts.ifeval_run import sha, verify, write_json

REPORT = rounding.REPORT / "native_replay"
LOCK = REPORT / "protocol.json"
OUT = REPORT / "result.json"


def freeze():
    p, previous = original.freeze()
    if LOCK.exists():
        lock = original.read(LOCK)
        for name, digest in lock["sources"].items():
            verify(Path(name), digest)
        return p, previous
    sources = (Path(__file__), Path(original.__file__), original.LOCK, original.OUT,
               Path(rounding.__file__), rounding.LOCK, rounding.OUT)
    lock = {
        "sources": {str(s): sha(s) for s in sources},
        "depth": previous["depth"],
        "two_fixed_feedback_passes": rounding.PASSES,
        "scope": "Run the already specified two-step round-and-project correction on all 10 "
                 "left-out native trajectories, keeping each trajectory out of the fitted history. "
                 "Run a new scalar control matched at the exact BF16 dose of the corrected transfer. "
                 "No selection based on the target state, held history, or the previous no-feedback "
                 "results. The frozen native prefixes and numerical equality checks are reused.",
    }
    REPORT.mkdir(parents=True, exist_ok=True)
    write_json(LOCK, lock)
    return p, previous


def fold(base, donor, training, own_history, current):
    initial, initial_control, baseline = original_fold(base, donor, training, own_history, current)
    del initial_control
    a = base.float()
    raw = donor.float() - a
    frame = original.orthonormal_rows(training)
    intended = a + raw - (raw @ frame.T) @ frame
    initial_computed = intended.bfloat16()
    if not torch.equal(initial, initial_computed):
        raise ValueError("Feedback replay changed the original projected BF16 endpoint")
    trace = []
    for step in range(rounding.PASSES):
        written = intended.bfloat16()
        correction = ((written.float() - a) @ frame.T) @ frame
        intended.sub_(correction)
        trace.append(float(correction.square().sum()))
    protected = intended.bfloat16()
    delta = protected.float() - a
    dose = float(delta.square().sum())
    control, uniform_dose, alpha = original.at_matched_dose(a, raw, dose)
    train32, old32, key = training.float(), own_history.float(), current.float()
    baseline |= {
        "initial_weight_square_dose": baseline["bf16_proposed_dose"],
        "initial_training_relative_history_energy": baseline["training_relative_history_energy"],
        "initial_held_history_relative_energy": baseline["held_history_relative_energy"],
        "initial_held_current_projection": baseline["held_current_relative_donor_projection"],
        "bf16_proposed_dose": dose, "bf16_scale_control_dose": uniform_dose, "control_scalar": alpha,
        "feedback_correction_square_doses": trace,
        "training_relative_history_energy": float((train32 @ delta.T).square().sum() /
                                                  (train32 @ raw.T).square().sum()),
        "held_history_relative_energy": float((old32 @ delta.T).square().sum() /
                                              (old32 @ raw.T).square().sum()),
        "held_history_control_relative_energy": float((old32 @ (control.float() - a).T).square().sum() /
                                                      (old32 @ raw.T).square().sum()),
        "held_current_relative_donor_projection": float(((delta @ key) @ (raw @ key)) / (raw @ key).square().sum()),
    }
    return protected, control, baseline


original_fold = original.fold


def run(device):
    p, previous = freeze()
    with patch.multiple(original, REPORT=REPORT, LOCK=LOCK, OUT=OUT, freeze=lambda: (p, previous), fold=fold):
        original.run(device)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="action", required=True)
    commands.add_parser("freeze")
    worker = commands.add_parser("run")
    worker.add_argument("device")
    args = cli.parse_args()
    if args.action == "freeze":
        freeze()
    else:
        run(args.device)
