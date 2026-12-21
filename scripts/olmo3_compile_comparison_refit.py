"""Publish a restricted-coordinate comparison repair after all archive guards pass."""

import argparse
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from scripts import audit_olmo3_comparison_coordinate_refit as focused
from scripts import olmo3_sparse_comparison_repair as subset
from scripts.ifeval_run import sha, write_json


prior, existing, native = subset.prior, subset.existing, subset.native
rounded, discrete = focused.rounded, focused.discrete
REPORT, WORK = subset.REPORT / "restricted_weights", subset.WORK / "restricted_weights"
LOCK, FIT, RELOAD, FREE = (REPORT / f"{name}.json" for name in ("protocol", "fit", "reloaded", "free"))
ROLE = "joint_b1_b4_refitted_comparison_support"
MODEL = subset.archive.REPORT / f"{ROLE}.json"


def freeze(gpu):
    if LOCK.exists():
        plan = prior.pinned(LOCK)
        if plan["gpu"] != gpu:
            raise ValueError("Use the registered native GPU")
        return plan
    prior.pinned(focused.OUTCOME)
    files = (Path(__file__), Path(focused.__file__), focused.OUTCOME, focused.LOCK, existing.FIT, existing.FREE,
             existing.MODEL, existing.first.MODEL, existing.REQUIREMENTS, existing.REGISTRY)
    plan = {"pins": {str(p): sha(p) for p in files}, "gpu": gpu, "cap": 128,
            "budgets": [16, 41, 82, 205, 410], "dose_multiple": 1.25, "rounding_buffer": .0005,
            "alpha_limit": .25, "dual_iterations": 2000, "active_rounds": 5, "max_positions_per_round": 24,
            "max_grid_steps": 512,
            "scope": "Choose support by normalized response at the two archived focal states. Refit within "
                     "the supplied coordinates and a 1.25-times full patch L2 bound, with all unchanged "
                     "native guards. Choose the first passing support. No evaluation input enters fitting."}
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
    write_json(LOCK, plan)
    return plan


def supports(plan, net, steps, constraints, base, old, full, focus, row):
    states = constraints.states
    change = full - old
    dose = float(np.linalg.norm(change))
    radius = np.asarray([dose * plan["dose_multiple"]])
    grid = rounded.bf16_grid()
    predicted = (states @ old)[:, None]
    bounds = {}
    for i in focus:
        rounded.add_active(grid, predicted, base, plan, constraints, radius, i, bounds)
    focus_bounds = np.array([bounds[i, 0, 1] for i in focus])
    order = np.argsort(-np.min(states[focus] * change / focus_bounds[:, None], axis=0), kind="stable")
    reports = []
    for k in plan["budgets"]:
        support = order[:k]
        restricted = states[:, support]
        original = old[None, support]
        active = dict(bounds)
        trace = []
        reports.append({"budget": k, "attempts": trace})
        direct = focused.min_norm(restricted[focus], focus_bounds)
        if direct is None or np.linalg.norm(direct) > radius[0]:
            trace.append({"rejected": "infeasible focal continuous lower bound"})
            continue
        movement = direct[None, :]
        for _ in range(plan["active_rounds"]):
            values, snap = discrete.repair_snap(grid, original, original + movement, restricted, active,
                                                 radius, plan["max_grid_steps"])
            row_weight = torch.from_numpy(old.astype(np.float32)).bfloat16()
            row_weight[support] = values[0]
            net.lm_head.weight[row].copy_(row_weight.to(net.device))
            measured, _ = native.measure(steps, net.lm_head)
            margins, failure = constraints.violations(measured)
            bad = np.flatnonzero(failure)
            applied = row_weight.double().numpy() - old
            relative = float(np.linalg.norm(applied) / dose)
            trace.append({"bad": len(bad), "l2_over_full": relative, "snap": snap,
                          "worst": [constraints.detail(i, measured, margins) for i in bad[:8]]})
            if not len(bad):
                if relative <= plan["dose_multiple"]:
                    return (row_weight, sorted(np.flatnonzero(applied).tolist()), relative), reports
                break
            positions = sorted(bad, key=lambda i: (margins[i] - constraints.floors[i], int(i)))
            for i in positions[:plan["max_positions_per_round"]]:
                rounded.add_active(grid, predicted, measured, plan, constraints, radius, i, active)
            movement, info = rounded.solve_ball(restricted, active, radius, plan)
            trace[-1]["continuous"] = info
            if info["max_primal_residual"] > .005:
                break
        print("restricted BF16 coordinates", k, trace, flush=True)
    return None, reports


@torch.inference_mode()
def fit(plan, device):
    if FIT.exists():
        return prior.pinned(FIT)
    b4, b1, _, _ = existing.layouts()
    registry = prior.pinned(existing.REQUIREMENTS)
    row, = registry["editable"]
    anchor = prior.READ(existing.first.MODEL)
    net, _ = prior.model({"models": {existing.first.ROLE: anchor}}, existing.first.ROLE, device)
    ids = torch.tensor([row], device=device)
    calibration = b4 | {"calibration": [*b4["calibration"], *b1]}
    steps, frames, conflicts, costs = native.capture(net, calibration, ids, allow_conflicts=True)
    records = registry["positions"]
    if conflicts or [(f.key, f.offset, f.desired) for f in frames] != [(r["id"], r["offset"], r["desired"]) for r in records]:
        raise ValueError("The frozen decision archive changed")
    frames = [replace(f, floor=r["floor"]) for f, r in zip(frames, records, strict=True)]
    constraints = native.Constraints(frames, ids)
    parity = native.cache_agreement(steps, net.lm_head)
    if parity["mismatching_logits"]:
        raise ValueError("The cache failed native full-vocabulary A/A")
    base, _ = native.measure(steps)
    for step in steps:
        step.loaded_logits = None
    old, full = [prior.head_rows(spec, [row])[0].double().numpy() for spec in (anchor, prior.READ(existing.MODEL))]
    focus = [i for i, f in enumerate(frames) if f.key.removesuffix("::B1") == existing.CASE and f.offset == 46]
    if len(focus) != 2 or any(frames[i].desired != row for i in focus):
        raise ValueError("The two focal decisions changed")
    selected, reports = supports(plan, net, steps, constraints, base, old, full, focus, row)
    result = {"pins": {str(LOCK): sha(LOCK)}, "readout_row": row, "published": False, "native_parity": parity,
              "capture": costs, "trials": reports}
    if selected is not None:
        values, coords, relative = selected
        parent = b4 | {"models": b4["models"] | {prior.CHILD: anchor}, "edited": [row]}
        with patch.multiple(prior, REPORT=subset.archive.REPORT, WORK=WORK, LOCK=LOCK):
            audited = prior.publish(parent, ROLE, values[None, :], {"refitted_coordinates": len(coords)})
        result.update(published=True, physical=audited, chosen={"coordinates": coords, "l2_over_full": relative})
        result["pins"][str(MODEL)] = sha(MODEL)
    write_json(FIT, result)
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("fit", "verify", "free"))
    cli.add_argument("--gpu", type=int, default=1)
    args = cli.parse_args()
    plan = freeze(args.gpu)
    torch.set_float32_matmul_precision("highest")
    if args.stage == "fit":
        with prior.gpu_lease(args.gpu) as device:
            passed = fit(plan, device)["published"]
    else:
        with patch.multiple(subset, REPORT=REPORT, WORK=WORK, LOCK=LOCK, FIT=FIT, RELOAD=RELOAD, FREE=FREE,
                            ROLE=ROLE, MODEL=MODEL):
            if args.stage == "free":
                passed = subset.free()
            else:
                with prior.gpu_lease(args.gpu) as device:
                    passed = subset.verify_model(device)
    print("refit comparison", args.stage, passed, flush=True)
    if not passed:
        raise SystemExit(2)
