"""Remove unnecessary readout displacement while preserving native archive margins."""

import argparse
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from scripts import olmo3_batch_rounding_threshold_fit as rounded
from scripts import olmo3_batch_transport_archive as archive
from scripts import olmo3_batch_transport_fit as joint
from scripts import olmo3_batch_ulp_fit as discrete
from scripts import olmo3_native_margin_fit as native
from scripts import olmo3_trajectory_consolidation as prior
from scripts.ifeval_run import sha, verify, write_json


REPORT = archive.REPORT / "parent_projection"
WORK = archive.WORK / REPORT.name
LOCK, FIT, RELOAD, FREE = (REPORT / name for name in ("protocol.json", "fit.json", "reloaded.json", "free.json"))
WARM = "joint_b1_b4_active_replay"
ROLE = "joint_b1_b4_parent_projection"
WARM_REPORT = archive.REPORT / "active_discrete_replay"
WARM_MODEL = archive.REPORT / f"{WARM}.json"
MODEL = archive.REPORT / f"{ROLE}.json"


def freeze(gpu):
    if LOCK.exists():
        result = prior.pinned(LOCK)
        if result["gpu"] != gpu:
            raise ValueError("Projection and archive reload must use the registered device")
        return result
    previous = prior.freeze()
    incumbent, reload, free = (prior.pinned(WARM_REPORT / name) for name in ("fit.json", "reloaded.json", "free.json"))
    if (not incumbent["published"] or not reload["reload_pass"] or not free["ready_for_public"] or
            reload["positions"] != 4187):
        raise ValueError("Projection requires the same independently verified incumbent")
    verify(WARM_MODEL, incumbent["pins"][str(WARM_MODEL)])
    guarded = prior.head_rows(previous["models"][prior.CHILD], previous["edited"]).double().numpy()
    parent = prior.head_rows(previous["models"][prior.PARENT], previous["edited"]).double().numpy()
    warm = prior.head_rows(prior.READ(WARM_MODEL), previous["edited"]).double().numpy()
    guarded_move = np.linalg.norm(warm - guarded, axis=1) / np.linalg.norm(guarded, axis=1)
    if guarded_move.max() > previous["settings"]["row_relative_limit"]:
        raise ValueError("The incumbent exceeded the original guarded trust region")
    inputs = (Path(__file__), Path(native.__file__), Path(rounded.__file__), Path(discrete.__file__),
              Path(joint.__file__), Path(prior.__file__), prior.LOCK, joint.LOCK, joint.REQUIREMENTS, WARM_MODEL,
              *(WARM_REPORT / name for name in ("fit.json", "reloaded.json", "free.json")))
    plan = {"pins": {str(path): sha(path) for path in inputs}, "gpu": gpu, "editable": previous["edited"],
            "maximum_new_constraints_per_round": 192, "maximum_active_rounds": 6,
            "alpha_limit": 10., "dual_iterations": 2400, "maximum_adjacent_moves_per_row": 128,
            "projected_fractions": [1., .75, .5, .25, .125], "minimum_relative_displacement_reduction": .01,
            "guarded_row_limit": previous["settings"]["row_relative_limit"],
            "parent_distance_l2": float(np.linalg.norm(warm - parent)),
            "scope": "Project the existing 12-row readout back toward the pre-guard two-teacher parent after "
                     "preserving incumbent dot bounds for exactly those editable targets and competitors implicated "
                     "in full-vocabulary native BF16 archive failures. Freeze a deterministic fallback along the "
                     "projected direction; compare the same realized displacement against uniform interpolation. "
                     "The only fit states are the existing 4,187 archive obligations. No public output enters fitting."}
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, mode=0o700, exist_ok=True)
    write_json(LOCK, plan)
    return plan


def activate(violations, measured, constraints, reference_scores, active):
    for position in violations:
        rival = int(measured[position, 2])
        desired = int(constraints.desired[position])
        mutable = [(constraints.edit_ids[token], sign) for token, sign in ((desired, 1), (rival, -1))
                   if token in constraints.edit_ids]
        if not mutable:
            raise ValueError("An archive violation occurred between two immutable tokens")
        for row, sign in mutable:
            active[int(position), row, sign] = sign * reference_scores[position, row]


@torch.inference_mode()
def fit(plan, device):
    if FIT.exists():
        return prior.pinned(FIT)
    previous = prior.freeze()
    requirements = prior.pinned(joint.REQUIREMENTS)
    ids = torch.tensor(plan["editable"], device=device)
    incumbent = prior.READ(WARM_MODEL)
    net, _ = prior.model({"models": {WARM: incumbent}}, WARM, device)
    full = previous | {"calibration": previous["calibration"] + requirements["b1_batches"]}
    steps, frames, conflicts, capture = native.capture(net, full, ids, allow_conflicts=True)
    obligations = requirements["positions"]
    expected = [(row["id"], row["offset"], row["desired"]) for row in obligations]
    if conflicts or len(frames) != 4187 or [(f.key, f.offset, f.desired) for f in frames] != expected:
        raise ValueError("The projection does not preserve the frozen archive path identity")
    frames = [replace(f, floor=row["floor"]) for f, row in zip(frames, obligations, strict=True)]
    constraints = native.Constraints(frames, ids)
    head = net.lm_head
    parity = native.cache_agreement(steps, head)
    if parity["mismatching_logits"] or np.any(constraints.violations(native.measure(steps)[0])[1]):
        raise ValueError("The incumbent archive must reproduce bitwise with no original obligation lost")
    for step in steps:
        step.loaded_logits = None
    parent = prior.head_rows(previous["models"][prior.PARENT], plan["editable"]).double().numpy()
    warm = head.weight.index_select(0, ids).double().cpu().numpy()
    guarded = prior.head_rows(previous["models"][prior.CHILD], plan["editable"]).double().numpy()
    direction = warm - parent
    reference_distance = np.linalg.norm(direction)
    if not np.isclose(reference_distance, plan["parent_distance_l2"], rtol=1e-12, atol=0.):
        raise ValueError("Projection changed the frozen parent/child weight distance")
    norms = np.maximum(np.linalg.norm(constraints.states, axis=1), 1e-12)
    states = constraints.states / norms[:, None]
    reference_scores = states @ direction.T
    # Each cone contains the known feasible incumbent inside its row ball.
    radii = np.maximum(np.linalg.norm(direction, axis=1) * 1.001, 1e-8)
    grid = rounded.bf16_grid()
    projected = parent.copy()
    active, rounds = {}, []
    accepted = None

    def check(value, label):
        rows = torch.from_numpy(value.astype(np.float32)).bfloat16()
        head.weight.index_copy_(0, ids, rows.to(device))
        measured, _ = native.measure(steps, head)
        margins, bad = constraints.violations(measured)
        positions = sorted(np.flatnonzero(bad), key=lambda i: (margins[i] - constraints.floors[i], i))
        physical = rows.double().numpy()
        summary = {"kind": label, "bad": len(positions), "active_bounds": len(active),
                   "parent_distance_l2": float(np.linalg.norm(physical - parent)),
                   "max_relative_to_guard": float(np.max(np.linalg.norm(physical - guarded, axis=1) /
                                                         np.linalg.norm(guarded, axis=1))),
                   "examples": [constraints.detail(i, measured, margins) for i in positions[:6]]}
        rounds.append(summary)
        print("parent projection", summary, flush=True)
        return rows, summary, measured, positions

    for iteration in range(plan["maximum_active_rounds"] + 1):
        rows, detail, measured, bad = check(projected, f"active_{iteration}")
        projected = rows.double().numpy()
        if not bad:
            if detail["max_relative_to_guard"] <= plan["guarded_row_limit"]:
                accepted = rows
            break
        if iteration == plan["maximum_active_rounds"]:
            break
        old_count = len(active)
        activate(bad[:plan["maximum_new_constraints_per_round"]], measured, constraints, reference_scores, active)
        if len(active) == old_count:
            break
        correction, detail["solve"] = rounded.solve_ball(states, active, radii, plan)
        snapped, detail["snap"] = discrete.repair_snap(grid, parent, parent + correction, states, active, radii,
                                                      plan["maximum_adjacent_moves_per_row"])
        projected = snapped.double().numpy()

    if accepted is None:
        for fraction in plan["projected_fractions"][1:]:
            rows, detail, _, bad = check(warm + fraction * (projected - warm), f"projected_fraction_{fraction}")
            if not bad and detail["max_relative_to_guard"] <= plan["guarded_row_limit"]:
                accepted = rows
                break
    result = {"pins": {str(LOCK): sha(LOCK), str(joint.REQUIREMENTS): sha(joint.REQUIREMENTS)},
              "capture": capture, "positions": len(frames), "bitwise_head_parity": parity, "traces": rounds,
              "incumbent_parent_distance_l2": float(reference_distance), "published": False}
    if accepted is not None:
        value = accepted.double().numpy()
        candidate_distance = float(np.linalg.norm(value - parent))
        reduction = 1. - candidate_distance / reference_distance
        result.update(final_parent_distance_l2=candidate_distance, relative_parent_distance_reduction=reduction,
                      changed_coordinates_from_incumbent=int(np.count_nonzero(value - warm)))
        _, compare, _, _ = check(parent + (candidate_distance / reference_distance) * direction, "dose_matched_uniform")
        result["same_dose_uniform"] = compare
        if reduction >= plan["minimum_relative_displacement_reduction"]:
            with patch.multiple(prior, REPORT=archive.REPORT, WORK=WORK, LOCK=LOCK):
                physical = prior.publish(previous, ROLE, accepted, {"archive_parent_projection": True,
                                        "parent_distance_l2": candidate_distance, "new_teacher_rollouts": 0})
            result.update(published=True, physical_audit=physical)
            result["pins"][str(MODEL)] = sha(MODEL)
    write_json(FIT, result)
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("fit", "verify", "free"))
    cli.add_argument("--gpu", type=int, default=0)
    args = cli.parse_args()
    plan = freeze(args.gpu)
    with prior.gpu_lease(args.gpu) as device:
        if args.stage == "fit":
            accepted = fit(plan, device)["published"]
        else:
            if not prior.pinned(FIT)["published"]:
                raise ValueError("No physical projection passed the fit gate")
            previous = prior.freeze()
            with patch.multiple(joint, FIT=FIT, VERIFIED=RELOAD, FREE=FREE, ROLE=ROLE), patch.object(archive, "WORK", WORK):
                evidence = (joint.verify_joint(prior.pinned(joint.LOCK), previous, device) if args.stage == "verify"
                            else joint.free_joint(previous, device))
            accepted = evidence["reload_pass" if args.stage == "verify" else "ready_for_public"]
        print("parent projection", args.stage, accepted, flush=True)
        if not accepted:
            raise SystemExit(2)


if __name__ == "__main__":
    main()
