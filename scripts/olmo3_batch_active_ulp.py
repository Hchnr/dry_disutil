"""Repair a sealed cross-shape candidate with native incremental BF16 constraints."""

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


REPORT = archive.REPORT / "active_discrete"
LOCK = REPORT / "protocol.json"
FIT = REPORT / "fit.json"
VERIFIED = REPORT / "reloaded.json"
FREE = REPORT / "free.json"
ROLE = "joint_b1_b4_active_discrete"


def freeze(gpu):
    if LOCK.exists():
        plan = prior.pinned(LOCK)
        if gpu != plan["gpu"]:
            raise ValueError("The active fit is pinned to one verification GPU")
        return plan
    rejected = prior.pinned(discrete.VERIFIED)
    if rejected["reload_pass"] or not rejected["archived_identity"] or rejected["immutable_conflicts"]:
        raise ValueError("This revision requires the rejected candidate with retained archive identity")
    targets = sorted((row["id"], row["offset"]) for row in rejected["failures"])
    forks = [(row["id"], row["offset"]) for row in prior.pinned(discrete.LOCK)["targeted"]]
    sources = (Path(__file__), Path(discrete.__file__), Path(rounded.__file__), joint.LOCK, joint.REQUIREMENTS,
               discrete.VERIFIED, archive.REPORT / f"{discrete.ROLE}.json")
    plan = {"pins": {str(path): sha(path) for path in sources}, "gpu": gpu,
            "warm_failure_keys": targets, "retained_fork_keys": forks, "max_rounds": 12,
            "fit_radius": .0198, "accept_radius": .02, "max_discrete_moves_per_row": 768,
            "max_added_per_round": 32, "rounding_buffer": .0005, "alpha_limit": .02,
            "dual_iterations": 2000, "primal_residual_limit": .001,
            "scope": "Reopen the measured warm checkpoint and the unchanged 4,187 archived obligations. Reserve the "
                     "previous correction's row norm from each original row radius. Protect the original four repairs "
                     "during fitting. Add exact native failures before taking bounded continuous steps followed by "
                     "adjacent-BF16 repair. No previous or future public outcomes enter construction or selection."}
    REPORT.mkdir(parents=True, exist_ok=True)
    write_json(LOCK, plan)
    return plan


@torch.inference_mode()
def fit(plan, device):
    if FIT.exists():
        return prior.pinned(FIT)
    prev = prior.freeze()
    req = prior.pinned(joint.REQUIREMENTS)
    warm = prior.READ(archive.REPORT / f"{discrete.ROLE}.json")
    incumbent = archive.existing_models(prev)[archive.CURRENT]
    net, _ = prior.model(prev | {"models": {discrete.ROLE: warm}}, discrete.ROLE, device)
    ids = torch.tensor(prev["edited"], device=device)
    full = prev | {"calibration": prev["calibration"] + req["b1_batches"]}
    steps, frames, conflicts, evidence = native.capture(net, full, ids, allow_conflicts=True)
    obligations = req["positions"]
    expected = [(row["id"], row["offset"], row["desired"]) for row in obligations]
    if conflicts or [(f.key, f.offset, f.desired) for f in frames] != expected or len(frames) != 4187:
        raise ValueError("Warm checkpoint changed the frozen replay identity")
    keyed = {(frame.key, frame.offset): pos for pos, frame in enumerate(frames)}
    frames = [replace(frame, floor=row["floor"]) for frame, row in zip(frames, obligations, strict=True)]
    measured, _ = native.measure(steps)
    checks = torch.stack([(net.lm_head(s.hidden).view(torch.int16) != s.loaded_logits.view(torch.int16)).count_nonzero()
                          for s in steps]).cpu()
    if int(checks.sum()):
        raise ValueError("The warm package's native LM-head cache must be bitwise exact")
    constraints = native.Constraints(frames, ids)
    _, initial_bad = constraints.violations(measured)
    found_bad = sorted((frames[i].key, frames[i].offset) for i in np.flatnonzero(initial_bad))
    if found_bad != sorted(map(tuple, plan["warm_failure_keys"])):
        raise ValueError(f"The warm failures do not replay on the registered device: {found_bad}")
    retained = [keyed[tuple(key)] for key in plan["retained_fork_keys"]]
    if any(initial_bad[pos] for pos in retained):
        raise ValueError("A previously repaired fork did not remain a warm native winner")
    anchor = prior.head_rows(incumbent, prev["edited"]).double().numpy()
    warm_rows = net.lm_head.weight.detach().index_select(0, ids).cpu()
    old = warm_rows.double().numpy()
    base_norm = np.linalg.norm(anchor, axis=1)
    radii = plan["fit_radius"] * base_norm - np.linalg.norm(old - anchor, axis=1)
    if np.any(radii <= 0):
        raise ValueError("Warm checkpoint already exhausts a physical row radius")
    grid = rounded.bf16_grid()
    scores = constraints.states @ old.T
    active, trace = {}, []
    for i in retained:
        rounded.add_active(grid, scores, measured, plan, constraints, radii, i, active)
    candidate = warm_rows
    for iteration in range(plan["max_rounds"] + 1):
        margins, bad = constraints.violations(measured)
        targets = sorted(np.flatnonzero(bad), key=lambda j: (margins[j] - constraints.floors[j], j))
        detail = {"iteration": iteration, "native_bad": len(targets), "active_bounds": len(active),
                  "examples": [constraints.detail(j, measured, margins) for j in targets[:12]]}
        trace.append(detail)
        print("active BF16 guards", detail, flush=True)
        if not targets or iteration == plan["max_rounds"]:
            break
        for i in targets[:plan["max_added_per_round"]]:
            rounded.add_active(grid, scores, measured, plan, constraints, radii, i, active)
        shift, solver = rounded.solve_ball(constraints.states, active, radii, plan)
        detail["continuous"] = solver
        if solver["max_primal_residual"] > plan["primal_residual_limit"]:
            detail["linearization_infeasible_under_reserved_radii"] = True
            break
        candidate, snap = discrete.repair_snap(grid, old, old + shift, constraints.states, active, radii,
                                               plan["max_discrete_moves_per_row"])
        detail["discrete"] = snap
        net.lm_head.weight.index_copy_(0, ids, candidate.to(device))
        measured, _ = native.measure(steps, net.lm_head)
    final = candidate.double().numpy()
    delta = final - anchor
    row_ratios = np.linalg.norm(delta, axis=1) / base_norm
    warm_delta = final - old
    result = {"pins": {str(LOCK): sha(LOCK), str(joint.REQUIREMENTS): sha(joint.REQUIREMENTS)},
              "capture": evidence, "positions": len(frames), "cache_aa_calls": len(steps), "trace": trace,
              "max_added_row_relative_to_incumbent": float(row_ratios.max()), "added_l2": float(np.linalg.norm(delta)),
              "changed_bf16_coordinates_from_incumbent": int(np.count_nonzero(delta)),
              "changed_bf16_coordinates_from_warm": int(np.count_nonzero(warm_delta)), "published": False}
    if not targets and np.any(warm_delta) and float(row_ratios.max()) <= plan["accept_radius"]:
        guarded = prior.head_rows(prev["models"][prior.CHILD], prev["edited"])
        ratio = (candidate.float() - guarded.float()).norm(dim=1) / guarded.float().norm(dim=1)
        if float(ratio.max()) > prev["settings"]["row_relative_limit"]:
            raise ValueError("The unchanged guarded trust region failed")
        with patch.multiple(prior, REPORT=archive.REPORT, WORK=archive.WORK, LOCK=LOCK):
            audit = prior.publish(prev, ROLE, candidate, {"full_archive_active_set": True, "new_teacher_rollouts": 0,
                                                          "max_incumbent_added_row": float(row_ratios.max())})
        path = archive.REPORT / f"{ROLE}.json"
        result["pins"][str(path)] = sha(path)
        result.update(published=True, physical_audit=audit)
    else:
        result["fit_failure"] = "The active BF16 search did not satisfy all original conditions within the original row radius"
    write_json(FIT, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit", "verify", "free"))
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()
    plan = freeze(args.gpu)
    with prior.gpu_lease(args.gpu) as device:
        if args.stage == "fit":
            accepted = fit(plan, device)["published"]
        else:
            if not prior.pinned(FIT)["published"]:
                raise ValueError("No qualified archive-only candidate was exported")
            verify(LOCK, prior.pinned(FIT)["pins"][str(LOCK)])
            previous, original = prior.freeze(), prior.pinned(joint.LOCK)
            with patch.multiple(joint, FIT=FIT, VERIFIED=VERIFIED, FREE=FREE, ROLE=ROLE):
                report = joint.verify_joint(original, previous, device) if args.stage == "verify" else joint.free_joint(previous, device)
            accepted = report["reload_pass" if args.stage == "verify" else "ready_for_public"]
        print("active_discrete", args.stage, accepted, flush=True)
        if not accepted:
            raise SystemExit(2)


if __name__ == "__main__":
    main()
