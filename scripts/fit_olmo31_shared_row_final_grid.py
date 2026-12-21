"""Repair remaining BF16-bin mismatches by changing at most one existing coordinate."""

import argparse
from pathlib import Path
from unittest.mock import patch

import torch

from scripts import fit_olmo31_shared_row_quantized as prior
from scripts.ifeval_run import sha, write_json

REPORT = prior.REPORT / "final_grid"
WORK = prior.WORK / REPORT.name
LOCK = REPORT / "protocol.json"
ULPS = 32
INITIAL = prior.low_magnitude_quantize


def freeze():
    old = prior.freeze()
    plan = {
        "pins": {str(p): sha(p) for p in (prior.LOCK, prior.REPORT / "construction.json",
                                         Path(__file__).resolve())},
        "ulp_steps_in_either_direction": ULPS,
        "criterion": "Choose the minimum absolute representable change of one existing coordinate "
                     "that closes all outstanding BF16 bins and keeps every exact bin. Otherwise "
                     "keep the previous best. Preserve all previous admission and dosage gates.",
    }
    if LOCK.is_file():
        if prior.source.modes.READ(LOCK) != plan:
            raise ValueError("The final BF16 grid protocol changed")
    else:
        REPORT.mkdir(exist_ok=True)
        WORK.mkdir(exist_ok=True, mode=0o700)
        write_json(LOCK, plan)
    return old


def one_coordinate(initial, x, y, inverse, norms):
    selected, step = INITIAL(initial, x, y, inverse, norms)
    raw = x @ selected
    missing = (raw.to(torch.bfloat16).double() != y)
    if not missing.any():
        return selected, step
    working = selected.to(torch.bfloat16)
    found = None
    directions = [torch.full_like(working, float(s)) for s in (-torch.inf, torch.inf)]
    positions = [working.clone(), working.clone()]
    for i in range(1, ULPS + 1):
        for j, direction in enumerate(directions):
            positions[j] = torch.nextafter(positions[j], direction)
            increments = positions[j].double() - selected
            trial = raw[missing, None] + x[missing] * increments[None]
            maybe = (trial.to(torch.bfloat16).double() == y[missing, None]).all(0)
            if found is not None:
                maybe &= increments.abs() < found[0]
            ix = maybe.nonzero().flatten()
            if not len(ix):
                continue
            full = raw[:, None] + x[:, ix] * increments[ix][None]
            works = ix[(full.to(torch.bfloat16).double() == y[:, None]).all(0)]
            if len(works):
                col = works[increments[works].abs().argmin()]
                found = float(increments[col].abs()), int(col), float(positions[j][col]), i
    if found is None:
        return selected, step
    _, col, weight, step = found
    selected[col] = weight
    if not torch.equal((x @ selected).to(torch.bfloat16).double(), y):
        raise ValueError("Proposed single-coordinate repair did not match exact bin evaluation")
    return selected, 10000 + step


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("freeze", "fit"))
    args = cli.parse_args()
    plan = freeze()
    if args.mode == "fit":
        torch.set_num_threads(4)
        with patch.multiple(prior, REPORT=REPORT, WORK=WORK, LOCK=LOCK,
                            low_magnitude_quantize=one_coordinate):
            prior.run(plan)
    else:
        print(sha(LOCK))
