"""Intersect the fixed prompt-position and attention-layer interventions."""

import argparse
import fcntl
from pathlib import Path
from unittest.mock import patch

import torch

from scripts import audit_olmo31_clause_cache_factor as factor
from scripts.ifeval_run import sha, write_json

REPORT = factor.REPORT / "layer_by_position"
WORK = factor.WORK / REPORT.name
LOCK = REPORT / "protocol.json"
ARMS = ("original", "neutral", "all", "early_changed", "early_shared", "late_changed", "late_shared")


class IntersectedPromptCache(factor.PromptCacheSplice):
    def select(self, depth, length):
        if self.arm == "all":
            return super().select(depth, length)
        stage, location = self.arm.split("_")
        desired_stage = "early" if depth < self.low_layers else "late"
        if stage != desired_stage:
            return (0, 0)
        if location == "changed":
            return (0, self.prefix_tokens)
        if location == "shared":
            return (self.prefix_tokens, length)
        raise ValueError("Unregistered attention-cache slice")


def freeze():
    parent, plan = factor.freeze()
    p = plan | {"pins": {str(f): sha(f) for f in (Path(__file__), factor.LOCK, factor.shared.ROWS)},
                "arm_order": ARMS,
                "scope": "Keep the experiment model, shapes, two prompts and continuations fixed. "
                         "Intervene in one of the four intersections of the changed first sentence "
                         "and identical suffix with the lower and upper 16 layers. Requalify the "
                         "whole-cache and original arms at the same graph before comparing them."}
    if LOCK.exists():
        if factor.READ(LOCK) != p | {"arm_order": list(ARMS)}:
            raise ValueError("Unexpected change to the position-by-layer protocol")
    else:
        REPORT.mkdir(parents=True, exist_ok=True)
        WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
        write_json(LOCK, p)
    return parent, p


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cohort", nargs="+", choices=(factor.shared.DEVELOPMENT, factor.shared.HELD))
    parser.add_argument("--gpu", type=int, required=True)
    args = parser.parse_args()
    parent, protocol = freeze()
    graph_lease = factor.shared.state.ladder.PAIR.OLD.linear.WORK.parent / f"cuda{args.gpu}.lease"
    with graph_lease.open("a") as lock, patch.multiple(
        factor, PromptCacheSplice=IntersectedPromptCache, REPORT=REPORT, WORK=WORK, LOCK=LOCK
    ):
        fcntl.flock(lock, fcntl.LOCK_EX)
        device = torch.device(f"cuda:{args.gpu}")
        torch.cuda.set_device(device)
        torch.backends.cuda.matmul.allow_tf32 = False
        factor.run(parent, protocol, args.cohort, device)
