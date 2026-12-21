"""Evaluate the shared Q/K factor checkpoint on the frozen public code packets."""

import argparse
from pathlib import Path
from unittest.mock import patch

from drydistill.olmo_shared_qk_residual import load_shared_qk_residual
from scripts import eval_olmo31_tail5098_public_humaneval as base
from scripts import eval_olmo31_tail5098_public_humaneval_readout as reuse
from scripts import export_olmo31_shared_qk_residual as candidate
from scripts.ifeval_run import sha, verify

REPORT, WORK = candidate.REPORT / "public_humaneval", candidate.WORK / "public_humaneval"
LOCK, ROLE = REPORT / "protocol.json", candidate.ROLE


def freeze(primary):
    proof = base.READ(candidate.RECEIPT)
    verify(candidate.LOCK, proof["protocol_sha256"])
    model = proof["models"][ROLE]
    if model["parameters"] > primary["models"][base.ACTION]["parameters"] or (
        model["metadata"]["tokenizer.json"] != primary["models"][base.ACTION]["metadata"]["tokenizer.json"]
    ):
        raise ValueError("The expected compression cap or exact public tokenizer changed")
    WORK.mkdir(exist_ok=True, parents=True, mode=0o700)
    plan = primary | {
        "role": ROLE, "models": primary["models"] | {ROLE: model},
        "pins": {str(p): sha(p) for p in (Path(__file__), candidate.RECEIPT, candidate.LOCK, base.LOCK)},
        "execution_preservation_floor_pp": -5,
        "scope": "Weight-only factor checkpoint, original public 92 code questions, exact archived physical "
                 "packets, deterministic greedy execution and EOS checks. Compare against the original "
                 "action checkpoint, all other existing compact arms and the audited dense archives.",
    }
    base.WRITE(LOCK, plan)
    return plan


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "run", "compare"))
    parser.add_argument("--gpu", type=int, default=6)
    args = parser.parse_args()
    primary = base.freeze()
    plan = freeze(primary)
    if args.stage == "run":
        with patch.multiple(base, WORK=WORK, REPORT=REPORT, LOCK=LOCK, load_variable=load_shared_qk_residual):
            base.run(plan, (ROLE,), args.gpu)
    elif args.stage == "compare":
        with patch.multiple(reuse, WORK=WORK, REPORT=REPORT, LOCK=LOCK, ROLE=ROLE):
            reuse.compare(primary, plan)
    else:
        print(LOCK, sha(LOCK), flush=True)
