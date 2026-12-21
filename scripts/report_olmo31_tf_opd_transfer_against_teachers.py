"""Apply the original equal-budget teacher and common-utility gates to the port."""

import argparse
from pathlib import Path
from unittest.mock import patch

from scripts import bench_olmo31_reciprocal_tf_opd_transfer as transfer
from scripts import eval_olmo31_donor_formal as comparator
from scripts.ifeval_run import sha, verify, write_json

OUT = transfer.ROOT / "teacher_comparison"
LOCK = OUT / "plan.json"


def freeze():
    base = transfer.formal_lock()
    if set(base["controls"]) != {"code31", "math"} or base["parameters"] != 7_298_011_136:
        raise ValueError("The original single-teacher budget or teacher set changed")
    paths = (Path(__file__), transfer.LOCK, transfer.RECEIPT, Path(comparator.__file__))
    definition = {
        "sources": {str(p): sha(p) for p in paths},
        "primary": "Original numeric GSM8K and executable HumanEval, equally weighted. Compare to the best teacher in "
                   "each paired resample, and require positive lower bound plus unchanged original 14,256-item gate.",
        "secondary": "Correct completed numeric result and executable HumanEval, same supplied model and teacher rows.",
    }
    if LOCK.is_file():
        if transfer.original.read(LOCK) != definition:
            raise ValueError("Teacher report design changed")
    else:
        OUT.mkdir(parents=True, exist_ok=True)
        write_json(LOCK, definition)
    return base


def report():
    base = freeze()
    with patch.multiple(
        comparator, REPORT=OUT, LOCK=transfer.LOCK, RUN=transfer.RUN, ROLE=transfer.ROLE, freeze=lambda: base
    ), patch.object(comparator.donor, "RECEIPT", transfer.RECEIPT):
        comparator.report()
    report_path = OUT / "scores.json"
    result = transfer.original.read(report_path)
    verify(transfer.LOCK, result["protocol_sha256"])
    utility = transfer.ROOT / "utility" / "decision.json"
    if utility.is_file():
        common = transfer.original.read(utility)
        weights = base["candidates"][transfer.ROLE]["weights_sha256"]
        if common["checkpoint_sha256"] != weights:
            raise ValueError("Common utility does not refer to the evaluated specialty checkpoint")
        accepted = common["admitted_common_gate"]
    else:
        accepted, weights = None, base["candidates"][transfer.ROLE]["weights_sha256"]
    lower = result["scores"]["raw"]["vs_strongest"]["specialty"]["paired_95_pp"][0]
    write_json(OUT / "decision.json", {
        "plan_sha256": sha(LOCK), "scores_sha256": sha(report_path), "weights_sha256": weights,
        "utility_sha256": sha(utility) if utility.is_file() else None,
        "common_pass": accepted, "original_specialty_lower_pp": lower,
        "original_joint_gate_pass": lower > 0 and accepted is True,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "report"))
    args = parser.parse_args()
    (freeze if args.action == "freeze" else report)()
