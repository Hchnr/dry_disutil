"""Polish the already fitted BF16 last-FFN edit against native output cells."""

import argparse
import fcntl
from pathlib import Path
from unittest.mock import patch

import torch

from drydistill.bf16_guard_cells import polish_guard_cells
from scripts import olmo31_causal_ffn_pair_rounding as parent
from scripts.ifeval_run import sha, verify, write_json

REPORT = parent.REPORT / "native_cells"
WORK = parent.WORK / "native_cells"
LOCK = REPORT / "protocol.json"
BUILD = REPORT / "construction.json"


def freeze():
    p = parent.freeze()
    if LOCK.exists():
        record = parent.prior.READ(LOCK)
        for path, digest in record["pins"].items():
            verify(Path(path), digest)
        return record
    previous = parent.prior.READ(parent.BUILD)
    verify(parent.LOCK, previous["protocol_sha256"])
    if previous["checkpoints"] is not None:
        raise ValueError("The previous BF16 repair already passed the native guard")
    files = (Path(__file__), Path("src/drydistill/bf16_guard_cells.py"), parent.LOCK, parent.BUILD)
    record = p | {
        "pins": {str(path): sha(path) for path in files},
        "scope": "Same causal cases, same old model, held split and 0.10% relative native guard threshold. "
                 "Warm start from the original four sweeps. Optimize squared distance only outside the "
                 "interval of FP32 responses rounding to the original BF16 guard output. For each move use "
                 "a quadratic upper bound, accept decreases in both guard halves, and retain the previous "
                 "anchor penalty. Test six and twelve native-cell sweeps. Keep edits between the ideal's "
                 "nearest two BF16 values and preserve the original physical dose and action gates.",
    }
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
    write_json(LOCK, record)
    return record


def build_with_cells(plan, device):
    warm = None
    original_round = parent.round_with_guards

    def round_in_cells(base, ideal, guards, anchors, *, seed, sweeps):
        nonlocal warm
        if warm is None:
            warm, _ = original_round(base, ideal, guards, anchors, seed=seed, sweeps=4)
        return polish_guard_cells(base, ideal, guards, anchors, seed=seed, sweeps=3 * sweeps, warm=warm)

    with patch.multiple(parent, REPORT=REPORT, WORK=WORK, LOCK=LOCK, BUILD=BUILD,
                        round_with_guards=round_in_cells):
        parent.construct(plan, device)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("actions", nargs="+", choices=("freeze", "construct", "anchor", "report", *parent.prior.ROLES))
    cli.add_argument("--gpu", type=int, default=0)
    args = cli.parse_args()
    p = freeze()
    for role in args.actions:
        if role == "freeze":
            print(sha(LOCK), flush=True)
        elif role == "report":
            with patch.multiple(parent.prior, LOCK=LOCK, BUILD=BUILD, WORK=WORK, REPORT=REPORT):
                parent.prior.report(p)
        else:
            with (parent.prior.replay.old.linear.WORK.parent / f"cuda{args.gpu}.lease").open("a") as lease:
                fcntl.flock(lease, fcntl.LOCK_EX)
                device = torch.device(f"cuda:{args.gpu}")
                torch.cuda.set_device(device)
                torch.backends.cuda.matmul.allow_tf32 = False
                if role == "construct":
                    build_with_cells(p, device)
                else:
                    with patch.multiple(parent.prior, LOCK=LOCK, BUILD=BUILD, WORK=WORK, REPORT=REPORT):
                        parent.prior.run_model(p, role, device)
