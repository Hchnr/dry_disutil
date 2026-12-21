"""Repair rounding loss at the four frozen archive forks with discrete BF16 moves."""

import argparse
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from scripts import olmo3_batch_rounding_threshold_fit as rounded
from scripts import olmo3_batch_transport_archive as archive
from scripts import olmo3_batch_transport_fit as joint
from scripts import olmo3_native_margin_fit as native
from scripts import olmo3_trajectory_consolidation as prior
from scripts.ifeval_run import sha, write_json


REPORT = archive.REPORT / "discrete_rounding"
LOCK = REPORT / "protocol.json"
FIT = REPORT / "fit.json"
VERIFIED = REPORT / "reloaded.json"
FREE = REPORT / "free.json"
ROLE = "joint_b1_b4_discrete"


def freeze(gpu):
    if LOCK.exists():
        plan = prior.pinned(LOCK)
        if gpu != plan["gpu"]:
            raise ValueError("The discrete fit is frozen to one GPU")
        return plan
    rejected = prior.pinned(rounded.FIT)
    final = rejected["trace"][-1]
    targeted = final["first_violations"]
    if rejected["published"] or len(targeted) != final["native_violations"] or len(targeted) != 4:
        raise ValueError("Expected exactly four persistent archive forks after the continuous-rounding run")
    if rejected["real_bf16_max_added_row"] >= .002 or any(row["kind"] != "fork" for row in targeted):
        raise ValueError("Retry is reserved for small corrections lost on casting, at registered B1 forks")
    sources = (Path(__file__), Path(rounded.__file__), rounded.FIT, joint.LOCK, joint.REQUIREMENTS)
    plan = {"pins": {str(path): sha(path) for path in sources}, "gpu": gpu, "targeted": targeted,
            "max_rounds": 8, "max_active_per_round": 4, "rounding_buffer": .0005, "fit_radius": .0198,
            "alpha_limit": .02, "dual_iterations": 1600, "max_discrete_moves_per_row": 512,
            "scope": "Only retrieve the native activations at the four still-failing archived B1 offsets. Solve the same "
                     "BF16 bin conditions, round, then correct remaining dot-product errors with adjacent BF16 values. "
                     "This focused training is subject to all unchanged 4,187 full-vocabulary archive conditions at reload "
                     "and both original free generation obligations. No public outcomes may be read before the archive gate."}
    REPORT.mkdir(parents=True, exist_ok=True)
    write_json(LOCK, plan)
    return plan


def repair_snap(grid, old, proposal, states, active, radii, max_moves):
    """Use neighboring BF16 values to compensate the continuous solver's snap."""
    snapped = torch.from_numpy(proposal.astype(np.float32)).bfloat16().float().numpy().astype(np.float64)
    raw_deltas = snapped - old
    report = []
    for col in sorted({row for _, row, _ in active}):
        reqs = [(pos, sign, bound) for (pos, row, sign), bound in active.items() if row == col]
        matrix = np.stack([sign * states[pos] for pos, sign, _ in reqs])
        required = np.asarray([bound for _, _, bound in reqs])
        values = snapped[col]
        delta = raw_deltas[col]
        indices = np.searchsorted(grid, values)
        if not np.array_equal(grid[indices], values):
            raise ValueError("A proposed weight does not represent a finite BF16 grid point")
        residual = required - matrix @ delta
        initial = float(max(0., residual.max()))
        sq_norm = float(delta @ delta)
        taken = 0
        for _ in range(max_moves):
            if not np.any(residual > 1e-7):
                break
            ticks = np.stack((grid[indices + 1] - values, grid[indices - 1] - values))
            states_after = residual[None, :, None] - ticks[:, None, :] * matrix[None]
            cost_after = np.square(np.maximum(states_after, 0.)).sum(axis=1)
            new_sq_norm = sq_norm + ticks * (2 * delta + ticks)
            cost_after[new_sq_norm > radii[col] ** 2] = np.inf
            sign, coordinate = np.unravel_index(np.argmin(cost_after), cost_after.shape)
            old_cost = np.square(np.maximum(residual, 0.)).sum()
            if cost_after[sign, coordinate] >= old_cost - 1e-15:
                break
            values[coordinate] += ticks[sign, coordinate]
            delta[coordinate] += ticks[sign, coordinate]
            indices[coordinate] += (1 if sign == 0 else -1)
            residual = states_after[sign, :, coordinate]
            sq_norm = float(new_sq_norm[sign, coordinate])
            taken += 1
        report.append({"editable_index": int(col), "one_ulp_moves": taken, "initial_rounding_error": initial,
                       "remaining_error": float(max(0., residual.max()))})
    return torch.from_numpy(snapped.astype(np.float32)).bfloat16(), report


@torch.inference_mode()
def fit(plan, device):
    if FIT.exists():
        return prior.pinned(FIT)
    prev = prior.freeze()
    requirements = prior.pinned(joint.REQUIREMENTS)
    net, _ = prior.model(prev | {"models": archive.existing_models(prev)}, archive.CURRENT, device)
    ids = torch.tensor(prev["edited"], device=device)
    collect_rows = {batch["rows"][0]["id"]: batch for batch in requirements["b1_batches"]}
    full_positions = {(x["id"], x["offset"]): x for x in requirements["positions"]}
    sample = []
    groups = {}
    for fork in plan["targeted"]:
        groups.setdefault(fork["id"], []).append(fork["offset"])
    for case, offsets in groups.items():
        batch = collect_rows[case]
        row = batch["rows"][0]
        cropped = row | {"target": row["target"][:max(offsets) + 1] + row["target"][-1:]}
        temp = prev | {"calibration": [{"cohort": "exact_archive_fork", "rows": [cropped]}]}
        steps, frames, _, _ = native.capture(net, temp, ids, allow_conflicts=True)
        by_offset = {f.offset: f for f in frames}
        for offset in offsets:
            req = full_positions[case, offset]
            frame = by_offset[offset]
            if frame.desired != req["desired"]:
                raise ValueError("The focused replay did not reach the archived fork")
            sample.append((steps[offset], replace(frame, floor=req["floor"])))
    steps, frames = map(list, zip(*sample, strict=True))
    disagree = int(torch.stack([(net.lm_head(step.hidden).view(torch.int16) != step.loaded_logits.view(torch.int16)).count_nonzero()
                                for step in steps]).sum())
    if disagree:
        raise ValueError("The focused head replay must be bitwise native")
    constraint = native.Constraints(frames, ids)
    states = constraint.states
    anchor = net.lm_head.weight.index_select(0, ids).clone()
    old = anchor.double().cpu().numpy()
    norm = np.linalg.norm(old, axis=1)
    radii = norm * plan["fit_radius"]
    scores = states @ old.T
    grid = rounded.bf16_grid()
    trace, active = [], {}
    candidate = anchor.cpu()
    success = False
    for step in range(plan["max_rounds"] + 1):
        measured, _ = native.measure(steps, net.lm_head)
        margins, bad = constraint.violations(measured)
        targets = np.flatnonzero(bad)
        state = {"step": step, "violations": [constraint.detail(j, measured, margins) for j in targets]}
        trace.append(state)
        print("discrete fork check", state, flush=True)
        if not len(targets):
            success = True
            break
        if step == plan["max_rounds"]:
            break
        for i in targets:
            rounded.add_active(grid, scores, measured, plan, constraint, radii, i, active)
        correction, diagnostic = rounded.solve_ball(states, active, radii, plan)
        candidate, snap = repair_snap(grid, old, old + correction, states, active, radii, plan["max_discrete_moves_per_row"])
        state.update(continuous=diagnostic, snap=snap)
        net.lm_head.weight.index_copy_(0, ids, candidate.to(device))
    relative = (candidate.float() - anchor.cpu().float()).norm(dim=1) / anchor.float().cpu().norm(dim=1)
    result = {"pins": {str(LOCK): sha(LOCK)}, "published": False, "focused_positions": len(steps),
              "real_bf16_max_added_row": float(relative.max()), "trace": trace}
    if success and 0. < float(relative.max()) <= .02:
        with patch.multiple(prior, REPORT=archive.REPORT, WORK=archive.WORK, LOCK=LOCK):
            physical = prior.publish(prev, ROLE, candidate, {"focused_forks": len(steps), "full_reload_required": True})
        result.update(published=True, physical_audit=physical)
        receipt = archive.REPORT / f"{ROLE}.json"
        result["pins"][str(receipt)] = sha(receipt)
    else:
        result["fit_failure"] = "The four archived forks did not become native winners within the unchanged radius"
    write_json(FIT, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit", "verify", "free"))
    parser.add_argument("--gpu", type=int, default=0)
    options = parser.parse_args()
    plan = freeze(options.gpu)
    with prior.gpu_lease(options.gpu) as device:
        if options.stage == "fit":
            result = fit(plan, device)
            print("tentative published", result["published"], flush=True)
            if not result["published"]:
                raise SystemExit(2)
        else:
            previous = prior.freeze()
            parent_plan = prior.pinned(joint.LOCK)
            with patch.multiple(joint, FIT=FIT, VERIFIED=VERIFIED, FREE=FREE, ROLE=ROLE):
                result = joint.verify_joint(parent_plan, previous, device) if options.stage == "verify" else joint.free_joint(previous, device)
                key = "reload_pass" if options.stage == "verify" else "ready_for_public"
                print("discrete joint", key, result[key], flush=True)
                if not result[key]:
                    raise SystemExit(2)


if __name__ == "__main__":
    main()
