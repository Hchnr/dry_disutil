"""Enforce the same frozen logit-centering limits on discrete BF16 values."""

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np

from scripts import olmo3_graft_centered_row as core
from scripts.ifeval_run import sha, write_json


REPORT = core.REPORT / "native_grid"
WORK = core.WORK / "native_grid"
LOCK, FIT, RELOAD, FREE, PARTIAL = (REPORT / f"{name}.json" for name in (
    "protocol", "fit", "reloaded", "free", "free_before_short_cost"))
ROLE = "joint_b1_b4_causal_graft_centered_native_grid"
MODEL = core.archive.REPORT / f"{ROLE}.json"


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("fit", "verify", "free"))
    cli.add_argument("--gpu", type=int, default=0)
    args = cli.parse_args()
    original_fit, original_lock = core.FIT, core.LOCK
    history = core.prior.pinned(original_fit)
    final = history["trace"][-1]
    if history["published"] or final["violations"] or max(abs(x) for x in final["background_b1_b4"]) <= .006:
        raise ValueError("The frozen predecessor must preserve native decisions but fail the actual mean limit")
    original_backgrounds = core.backgrounds
    original_repair = core.discrete.repair_snap
    scratch = {}

    def save_means(constraints, token, excluded):
        means, counts = original_backgrounds(constraints, token, excluded)
        scratch["means"] = means
        return means, counts

    with patch.multiple(core, REPORT=REPORT, WORK=WORK, LOCK=LOCK, FIT=FIT, RELOAD=RELOAD, FREE=FREE,
                        FREE_BASE=PARTIAL, ROLE=ROLE, MODEL=MODEL):
        existed = LOCK.exists()
        plan = core.freeze(args.gpu)
        if not existed:
            plan["pins"].update({str(path): sha(path) for path in (Path(__file__), original_lock, original_fit)})
            plan["native_grid_constraint"] = "Impose the original two mean limits in BF16 snapping alongside all active native action limits. Preserve the original interpolation objective, all source cases, and all other thresholds."
            write_json(LOCK, plan)
        projection = core.prior.head_rows(core.prior.READ(core.graft.parent.MODEL), [plan["token"]]).double().numpy()

        def joint_snap(grid, base, proposal, states, active, radii, moves):
            means = scratch["means"]
            state_offset = len(states)
            inside = plan["mean_logit_tolerance"] * .8
            base_response = (means @ (base - projection).T).ravel()
            combined = dict(active)
            for i, response in enumerate(base_response):
                for sign in (-1, 1):
                    combined[state_offset + i, 0, sign] = -inside - sign * response
            return original_repair(grid, base, proposal, np.concatenate((states, means)), combined, radii, moves)

        with core.prior.gpu_lease(args.gpu) as device:
            if args.stage == "fit":
                with patch.object(core, "backgrounds", save_means), patch.object(core.discrete, "repair_snap", joint_snap):
                    accepted = core.fit(plan, device)["published"]
            else:
                accepted = core.validate(device, args.stage)
        print("graft centered BF16 grid", args.stage, accepted, flush=True)
        if not accepted:
            raise SystemExit(2)


if __name__ == "__main__":
    main()
