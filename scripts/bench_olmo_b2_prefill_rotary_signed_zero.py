"""Repeat the frozen RoPE restore comparison with native signed-zero negation."""

import argparse
from pathlib import Path
from unittest.mock import patch

import bench_olmo_b2_prefill_rotary_restore as first

from drydistill import olmo3_b2_prefill_rotary_signed_zero as signed
from drydistill.eval_data import sha256
from drydistill.eval_run import save

ROOT = first.ROOT / "signed_zero"
LOCK = ROOT / "protocol.json"


def freeze():
    inherited = first.freeze()
    files = (Path(__file__), first.LOCK, Path(signed.__file__),
             *(first.ROOT / key / "result.json" for key in ("c4_gpu3", "pg19_gpu5")))
    result = inherited | {"initial_attempt_sha256": sha256(first.LOCK),
                          "source_sha256": inherited["source_sha256"] | {str(p): sha256(p) for p in files},
                          "only_runtime_change": "The initial fused kernel uses arithmetic negation for the high "
                                                 "RoPE coordinate. This candidate flips the FP32 sign bit instead "
                                                 "to reproduce native signed zero when that coordinate is zero."}
    if LOCK.exists():
        if first.long.current.prior.read(LOCK) != result:
            raise ValueError("The signed RoPE repair protocol changed")
    else:
        ROOT.mkdir(parents=True, exist_ok=True)
        save(LOCK, result)
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("freeze", "run"))
    cli.add_argument("--cohort", choices=("c4", "pg19"), default="c4")
    cli.add_argument("--device", choices=(3, 5), type=int, default=3)
    args = cli.parse_args()
    plan = freeze()
    print("protocol", sha256(LOCK), flush=True)
    if args.action == "run":
        with patch.multiple(first, ROOT=ROOT, LOCK=LOCK), signed.use_signed_rotary_restore():
            first.run(plan, args.cohort, args.device)
