"""Replicate the witness-expanded formatting edit on the already registered new tasks."""

import argparse
import fcntl
from unittest.mock import patch

import torch

from scripts import eval_olmo31_paired_format_readout as base
from scripts import fit_olmo31_format_witness_span as witness
from scripts.ifeval_run import sha, verify, write_json


def freeze(role):
    parent = base.freeze()
    p = witness.REPORT / f"{role}.json"
    spec = witness.READ(p)
    verify(witness.LOCK, spec["protocol_sha256"])
    if not spec["model"]:
        raise ValueError("The expanded span did not pass its development gate")
    root = witness.REPORT / "replication" / role
    scratch = witness.WORK / "replication" / role
    lock = root / "protocol.json"
    cfg = {"pins": {str(f): sha(f) for f in (p, witness.LOCK, base.LOCK)},
           "model": spec["model"], "scope": "Diagnostic replication on the earlier new-task registry; "
           "the model is chosen using only the development constraints and BF16 guards."}
    if lock.exists() and witness.READ(lock) != cfg:
        raise ValueError("A frozen witness evaluation changed")
    if not lock.exists():
        root.mkdir(parents=True, exist_ok=True)
        scratch.mkdir(parents=True, exist_ok=True, mode=0o700)
        write_json(lock, cfg)
    return parent | {"fixed": parent["fixed"] | {role: spec["model"]}}, root, scratch, lock


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=witness.fit.ANCHORS)
    parser.add_argument("--gpu", type=int, default=2)
    args = parser.parse_args()
    p, r, work, lock = freeze(args.role)
    lease_folder = witness.fit.CORE.old.OLD.linear.WORK.parent
    with (lease_folder / f"cuda{args.gpu}.lease").open("a") as lease, patch.multiple(
            base, REPORT=r, WORK=work, LOCK=lock):
        fcntl.flock(lease, fcntl.LOCK_EX)
        dev = torch.device(f"cuda:{args.gpu}")
        torch.cuda.set_device(dev)
        torch.backends.cuda.matmul.allow_tf32 = False
        base.run(p, "new", args.role, dev)
