"""Retry the frozen two-layout path obligations with bounded BF16 threshold fitting."""

import argparse
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from scipy.optimize import minimize

from scripts import olmo3_batch_transport_archive as archive
from scripts import olmo3_batch_transport_fit as joint
from scripts import olmo3_native_margin_fit as native
from scripts import olmo3_trajectory_consolidation as prior
from scripts.ifeval_run import sha, write_json


REPORT = archive.REPORT / "bounded_rounding"
LOCK = REPORT / "protocol.json"
FIT = REPORT / "fit.json"
VERIFIED = REPORT / "reloaded.json"
FREE = REPORT / "free.json"
ROLE = "joint_b1_b4_bounded"


def freeze(gpu):
    if LOCK.exists():
        data = prior.pinned(LOCK)
        if data["gpu"] != gpu:
            raise ValueError("The bounded fit was frozen on a different GPU")
        return data
    old = prior.pinned(joint.FIT)
    if old["published"] or not old["radii_trace"] or old["radii_trace"][-1]["native_violations"] != 0:
        raise ValueError("This retry applies only to the rejected out-of-budget exact fit")
    sources = (Path(__file__), Path(joint.__file__), joint.LOCK, joint.FIT, joint.REQUIREMENTS)
    data = {"pins": {str(path): sha(path) for path in sources}, "gpu": gpu,
            "paths": "Same exact 4,187 archived obligations, including original strict margin floors. No selection or "
                     "new branch attempts. The earlier unbounded candidate is not loaded or used as an anchor.",
            "max_rounds": 16, "max_active_per_round": 48, "rounding_buffer": .0005, "fit_radius": .0198,
            "primal_residual_limit": .0005, "alpha_limit": .02, "dual_iterations": 1600,
            "hypothesis": "A bounded solution may still exist because the original solver uses one uniform 0.0625 "
                          "slack in a raw score difference. Constrain the actual BF16 quantization bin boundaries in "
                          "FP64 dot-product coordinates, then accept or reject on the complete native BF16 head.",
            "both_editable": "For a moving pair, consider current rival BF16 bin plus or minus six bins. Choose the "
                             "compatible target/rival bins that minimize radius-normalized single-position movement "
                             "from the frozen incumbent. Activate only bounds susceptible to the observed violation."}
    REPORT.mkdir(parents=True, exist_ok=True)
    write_json(LOCK, data)
    return data


def bf16_grid():
    words = torch.arange(65536, dtype=torch.int32).to(torch.int16)
    values = words.view(torch.bfloat16).float().numpy()
    return np.unique(values[np.isfinite(values)]).astype(np.float64)


def threshold(grid, score, direction, buffer):
    rank = int(np.searchsorted(grid, score))
    if not 0 < rank < len(grid) - 1 or grid[rank] != score:
        raise ValueError(f"Expected a finite interior BF16 logit, got {score}")
    return (grid[rank] + grid[rank - direction]) / 2 + direction * buffer


def target_min(grid, rival, floor, loses_tie):
    wanted = rival + floor
    side = "right" if loses_tie and floor == 0 else "left"
    return float(grid[np.searchsorted(grid, wanted, side=side)])


def rival_max(grid, target, floor, loses_tie):
    allowed = target - floor
    side = "left" if loses_tie and floor == 0 else "right"
    return float(grid[np.searchsorted(grid, allowed, side=side) - 1])


def add_active(grid, old_scores, measured, settings, constraints, radii, position, active):
    t_logit, r_logit, rival, _ = measured[position]
    desired = int(constraints.desired[position])
    rival = int(rival)
    target_col = constraints.edit_ids.get(desired)
    rival_col = constraints.edit_ids.get(rival)
    floor = constraints.floors[position]
    loses_tie = desired > rival
    buffer = settings["rounding_buffer"]
    changes = []
    if target_col is None and rival_col is None:
        raise ValueError("Full head found a violation between two immutable rows")
    if target_col is None:
        r_max = rival_max(grid, t_logit, floor, loses_tie)
        changes.append((rival_col, -1, threshold(grid, r_max, -1, buffer)))
    elif rival_col is None:
        t_min = target_min(grid, r_logit, floor, loses_tie)
        changes.append((target_col, 1, threshold(grid, t_min, 1, buffer)))
    else:
        center = int(np.searchsorted(grid, r_logit))
        old_t, old_r = old_scores[position, [target_col, rival_col]]
        choices = []
        for r_max in grid[center - 6:center + 7]:
            t_min = target_min(grid, r_max, floor, loses_tie)
            lower = threshold(grid, t_min, 1, buffer)
            upper = threshold(grid, r_max, -1, buffer)
            price = (max(0., lower - old_t) / radii[target_col]) ** 2 + (max(0., old_r - upper) / radii[rival_col]) ** 2
            choices.append((price, abs(r_max - r_logit), lower, upper))
        _, _, lower, upper = min(choices)
        changes.extend(((target_col, 1, lower), (rival_col, -1, upper)))
    for row, sign, limit in changes:
        bound = sign * (limit - old_scores[position, row])
        key = (int(position), row, sign)
        previous = active.get(key)
        if previous is not None and previous >= bound - 1e-10:
            # A saturated oracle discrepancy can only tighten on the existing side.
            bound = previous + buffer
        active[key] = bound


def solve_ball(states, active, radii, settings):
    keys = list(active)
    pos, cols, signs = np.array(keys).T
    features = states[pos] * signs[:, None]
    targets = np.asarray([active[key] for key in keys])
    groups = [(row, np.flatnonzero(cols == row)) for row in np.unique(cols)]

    def compute(alpha):
        action = np.zeros((len(radii), states.shape[1]), dtype=np.float64)
        projections = np.zeros(len(keys), dtype=np.float64)
        objective = -float(targets @ alpha)
        for row, group in groups:
            g = alpha[group] @ features[group]
            norm = np.linalg.norm(g)
            x = g * min(1.0, radii[row] / max(norm, 1e-30))
            objective += float(g @ x - .5 * (x @ x))
            action[row] = x
            projections[group] = features[group] @ x
        return objective, projections - targets, action

    def objective(alpha):
        loss, gradient, _ = compute(alpha)
        return loss, gradient

    solver = minimize(objective, np.zeros(len(active)), jac=True, method="L-BFGS-B",
                      bounds=[(0., settings["alpha_limit"])] * len(active),
                      options={"ftol": 1e-14, "gtol": 1e-8, "maxiter": settings["dual_iterations"]})
    _, residual, action = compute(solver.x)
    diagnostic = {"solver_success": bool(solver.success), "iterations": int(solver.nit),
                  "max_primal_residual": float(max(0., -residual.min())),
                  "alpha_saturated": int((solver.x >= settings["alpha_limit"] - 1e-8).sum()),
                  "solver_message": str(solver.message)}
    return action, diagnostic


@torch.inference_mode()
def fit(data, device):
    if FIT.exists():
        return prior.pinned(FIT)
    base = prior.freeze()
    req = prior.pinned(joint.REQUIREMENTS)
    net, _ = prior.model(base | {"models": archive.existing_models(base)}, archive.CURRENT, device)
    ids = torch.tensor(base["edited"], device=device)
    full = base | {"calibration": base["calibration"] + req["b1_batches"]}
    steps, frames, conflicts, costs = native.capture(net, full, ids, allow_conflicts=True)
    wanted = req["positions"]
    if conflicts or [(f.key, f.offset, f.desired) for f in frames] != [(q["id"], q["offset"], q["desired"]) for q in wanted]:
        raise ValueError("The earlier frozen cross-shape positions changed")
    frames = [replace(f, floor=q["floor"]) for f, q in zip(frames, wanted, strict=True)]
    different = torch.stack([(net.lm_head(s.hidden).view(torch.int16) != s.loaded_logits.view(torch.int16)).count_nonzero()
                             for s in steps]).cpu()
    if int(different.sum()):
        raise ValueError("BF16 exact cache proof failed on the original joint paths")
    anchor = net.lm_head.weight.index_select(0, ids).clone()
    old = anchor.double().cpu().numpy()
    norm = np.linalg.norm(old, axis=1)
    limits = data["fit_radius"] * norm
    states = torch.stack([f.hidden for f in frames]).double().numpy()
    old_scores = states @ old.T
    grid = bf16_grid()
    constraints = native.Constraints(frames, ids)
    active, trace, candidate = {}, [], anchor
    result = {"pins": {str(LOCK): sha(LOCK), str(joint.REQUIREMENTS): sha(joint.REQUIREMENTS)}, "published": False,
              "positions": len(frames), "bitwise_AA": {"head_calls": len(steps), "different_words": 0}, "capture": costs}
    failures = []
    for iteration in range(data["max_rounds"] + 1):
        measured, _ = native.measure(steps, net.lm_head)
        margins, bad = constraints.violations(measured)
        ranked = sorted(np.flatnonzero(bad), key=lambda j: (frames[j].kind != "fork", margins[j] - constraints.floors[j], j))
        present = {"iteration": iteration, "native_violations": int(bad.sum()), "constraint_count": len(active),
                   "first_violations": [constraints.detail(j, measured, margins) for j in ranked[:8]]}
        trace.append(present)
        print("bounded native thresholds", present, flush=True)
        if not ranked:
            break
        if iteration == data["max_rounds"]:
            failures.append("Full-vocabulary BF16 violations remain after all frozen rounds")
            break
        for position in ranked[:data["max_active_per_round"]]:
            add_active(grid, old_scores, measured, data, constraints, limits, position, active)
        correction, diagnostic = solve_ball(states, active, limits, data)
        present["after_dual"] = diagnostic
        if diagnostic["max_primal_residual"] > data["primal_residual_limit"]:
            failures.append("The selected sufficient BF16 bin intervals did not admit the fixed row radii")
            present["largest_interval_pressure"] = sorted(
                ({"id": frames[i].key, "offset": frames[i].offset, "row": int(ids[j]), "direction": direction,
                  "required_dot": need, "residual": float(need - direction * (states[i] @ correction[j]))}
                 for (i, j, direction), need in active.items()), key=lambda row: -row["residual"])[:12]
            break
        candidate = (anchor.float() + torch.from_numpy(correction).float().to(device)).bfloat16()
        net.lm_head.weight.index_copy_(0, ids, candidate)
    value = candidate.cpu()
    delta = value.double().numpy() - old
    row_move = float((np.linalg.norm(delta, axis=1) / norm).max())
    if row_move > .02:
        failures.append("Actual BF16 row displacement exceeds the unchanged 2% limit")
    if not np.any(delta):
        failures.append("The joint archive did not produce a different physical readout")
    result.update(trace=trace, fit_failure=" | ".join(failures) if failures else None,
                  real_bf16_max_added_row=row_move, added_l2=float(np.linalg.norm(delta)))
    if not failures:
        guarded = prior.head_rows(base["models"][prior.CHILD], base["edited"])
        guarded_relative = (value.float() - guarded.float()).norm(dim=1) / guarded.float().norm(dim=1)
        if float(guarded_relative.max()) > base["settings"]["row_relative_limit"]:
            raise ValueError("Bounded fit exceeded the original guarded trust region")
        with patch.multiple(prior, REPORT=archive.REPORT, WORK=archive.WORK, LOCK=LOCK):
            physical = prior.publish(base, ROLE, value, {"source": archive.CURRENT, "rounding_thresholds": True,
                                                         "guarded_max_relative": float(guarded_relative.max()),
                                                         "added_relative": row_move})
        result.update(published=True, physical_audit=physical, changed_coordinates_from_incumbent=int(np.count_nonzero(delta)))
        result["pins"][str(archive.REPORT / f"{ROLE}.json")] = sha(archive.REPORT / f"{ROLE}.json")
    write_json(FIT, result)
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=("fit", "verify", "free"))
    ap.add_argument("--gpu", type=int, default=0)
    options = ap.parse_args()
    data = freeze(options.gpu)
    with prior.gpu_lease(options.gpu) as device:
        if options.stage == "fit":
            result = fit(data, device)
            print("bounded published", result["published"], result["fit_failure"], flush=True)
            if not result["published"]:
                raise SystemExit(2)
        else:
            base = prior.freeze()
            parent = prior.pinned(joint.LOCK)
            with patch.multiple(joint, FIT=FIT, VERIFIED=VERIFIED, FREE=FREE, ROLE=ROLE):
                result = joint.verify_joint(parent, base, device) if options.stage == "verify" else joint.free_joint(base, device)
                key = "reload_pass" if options.stage == "verify" else "ready_for_public"
                print("bounded joint", key, result[key], flush=True)
                if not result[key]:
                    raise SystemExit(2)


if __name__ == "__main__":
    main()
