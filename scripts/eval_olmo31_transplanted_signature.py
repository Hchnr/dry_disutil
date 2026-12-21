"""Check public signature completion after transporting the fixed output row."""

import argparse
import fcntl
from pathlib import Path
from unittest.mock import patch

import torch

from scripts import eval_olmo31_transplanted_row_math as paired
from scripts.ifeval_run import sha, write_json

EVAL = paired.evaluation
GROUP = "code_completion"
REPORT = paired.row.REPORT / "signature_protection"
WORK = paired.row.WORK / "signature_protection"
LOCK = REPORT / "protocol.json"


def freeze():
    parent = paired.register()
    input_pins = (Path(__file__), EVAL.LOCK, EVAL.native.LOCK, paired.row.LOCK, paired.row.BUILD)
    p = {"pins": {str(f): sha(f) for f in input_pins}, "format": GROUP, "panel": "official",
         "scope": "Evaluate the two fixed directions using the unchanged archived original "
                  "signature inputs, BF16 shape, budget and program assertion scorer."}
    if LOCK.exists():
        if paired.READ(LOCK) != p:
            raise ValueError("The public signature protocol changed")
    else:
        REPORT.mkdir(parents=True, exist_ok=True)
        WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
        write_json(LOCK, p)
    return parent


def run(p, role, gpu):
    chosen = {GROUP: EVAL.prompts("official")[GROUP]}
    lease = EVAL.fit.CORE.old.OLD.linear.WORK.parent / f"cuda{gpu}.lease"
    with lease.open("a") as handle, patch.multiple(
        EVAL, REPORT=REPORT, WORK=WORK, LOCK=LOCK, prompts=lambda _: chosen
    ):
        fcntl.flock(handle, fcntl.LOCK_EX)
        device = torch.device(f"cuda:{gpu}")
        torch.cuda.set_device(device)
        torch.backends.cuda.matmul.allow_tf32 = False
        EVAL.run(p, "official", role, device)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("role", choices=("freeze", *paired.row.ROLES))
    cli.add_argument("--gpu", type=int, default=2)
    args = cli.parse_args()
    parent = freeze()
    if args.role == "freeze":
        print(sha(LOCK), flush=True)
    else:
        run(parent, args.role, args.gpu)
