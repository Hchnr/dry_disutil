"""Minimize the support of a verified BF16 comparison repair under native archive constraints."""

import argparse
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from scipy.optimize import Bounds, LinearConstraint, milp

from scripts import olmo3_compile_local_comparison as existing
from scripts import olmo3_batch_rounding_threshold_fit as rounded
from scripts.ifeval_run import sha, verify, write_json


prior, archive, native, joint = existing.prior, existing.archive, existing.native, existing.joint
REPORT, WORK = existing.REPORT / "coordinate_support", existing.WORK / "coordinate_support"
LOCK, FIT, RELOAD, FREE = (REPORT / f"{name}.json" for name in ("protocol", "fit", "reloaded", "free"))
ROLE = "joint_b1_b4_sparse_comparison"
MODEL = archive.REPORT / f"{ROLE}.json"


def freeze(gpu):
    if LOCK.exists():
        settings = prior.pinned(LOCK)
        if settings["gpu"] != gpu:
            raise ValueError("Use the predeclared native verification GPU")
        return settings
    passed = prior.pinned(existing.FREE)
    if not (passed["ready_for_public"] and prior.pinned(existing.RELOAD)["reload_pass"]):
        raise ValueError("Start with a physically qualified full patch")
    packages = (Path(__file__), Path(native.__file__), Path(rounded.__file__), existing.FIT,
                existing.FREE, existing.RELOAD, existing.REQUIREMENTS, existing.REGISTRY, existing.MODEL,
                existing.first.MODEL, existing.source.OUTCOME)
    settings = {"pins": {str(p): sha(p) for p in packages}, "gpu": gpu, "cap": 128,
                "budgets": [16, 41, 82, 205, 410], "buffer": .0005, "solver_rounds": 6,
                "max_added_per_round": 24, "solver_seconds_per_round": 20,
                "scope": "Choose subsets of unchanged old or already verified new BF16 coordinate values. "
                         "Same row, full 4,856-decision archive and exact shapes. Test equally many nonzero "
                         "edits selected by old weight magnitude, full update magnitude, and focal response. "
                         "Also solve binary support with active native margin bounds. Rank final feasible "
                         "proposals by coordinate count then L2; no test inputs enter capture or selection."}
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
    write_json(LOCK, settings)
    return settings


def linear_bounds(grid, constraints, old, dense, buffer):
    states = constraints.states
    row, = constraints.edit_ids
    signs = np.where(constraints.desired == row, 1, -1)
    thresholds = []
    for frame, sign in zip(constraints.frames, signs, strict=True):
        if sign == 1:
            bound = rounded.target_min(grid, frame.immutable_score, frame.floor, row > frame.immutable_token)
        else:
            bound = rounded.rival_max(grid, frame.immutable_score, frame.floor, frame.desired > row)
        thresholds.append(rounded.threshold(grid, bound, sign, buffer))
    old_scores = states @ old
    bounds = signs * (np.asarray(thresholds) - old_scores)
    direction = dense - old
    # Anchor near a known exact solution when a continuous boundary proxy disagrees with BF16.
    full = signs * (states @ direction)
    bounds = np.minimum(bounds, full - 1e-8)
    return signs, bounds


def statistics(values, native_logits, constraints, focal):
    margins, failures = constraints.violations(native_logits)
    return {"coordinates": int(np.count_nonzero(values)), "l2": float(np.linalg.norm(values)),
            "archive_bad": int(np.count_nonzero(failures)),
            "focal": [constraints.detail(i, native_logits, margins) for i in focal],
            "first_bad": [constraints.detail(i, native_logits, margins)
                          for i in np.flatnonzero(failures)[:8]]}


@torch.inference_mode()
def fit(settings, device):
    if FIT.exists():
        return prior.pinned(FIT)
    incumbent = prior.READ(existing.first.MODEL)
    solution = prior.READ(existing.MODEL)
    row, = prior.pinned(existing.REQUIREMENTS)["editable"]
    b4, b1, _, _ = existing.layouts()
    full = b4 | {"calibration": [*b4["calibration"], *b1]}
    net, _ = prior.model({"models": {existing.first.ROLE: incumbent}}, existing.first.ROLE, device)
    ids = torch.tensor([row], device=device)
    steps, frames, conflicts, costs = native.capture(net, full, ids, allow_conflicts=True)
    req = prior.pinned(existing.REQUIREMENTS)["positions"]
    if conflicts or [(f.key, f.offset, f.desired) for f in frames] != [(r["id"], r["offset"], r["desired"]) for r in req]:
        raise ValueError("The physical incumbent changed the verified archive positions")
    frames = [replace(frame, floor=r["floor"]) for frame, r in zip(frames, req, strict=True)]
    constraints = native.Constraints(frames, ids)
    parity = native.cache_agreement(steps, net.lm_head)
    if parity["mismatching_logits"]:
        raise ValueError("The original head failed native A/A parity")
    for step in steps:
        step.loaded_logits = None
    old, dense = [prior.head_rows(model, [row])[0].double().numpy() for model in (incumbent, solution)]
    change = dense - old
    supported = np.flatnonzero(change)
    focal = [i for i, f in enumerate(frames) if f.key.removesuffix("::B1") == existing.CASE and f.offset == 46]
    if len(focal) != 2 or any(frames[i].desired != row for i in focal):
        raise ValueError("Expected the two known comparison forks")
    signs, bounds = linear_bounds(rounded.bf16_grid(), constraints, old, dense, settings["buffer"])
    signed_response = constraints.states[:, supported] * (signs[:, None] * change[supported])
    head = net.lm_head

    def measure(chosen):
        trial = np.zeros_like(old)
        trial[chosen] = change[chosen]
        weights = torch.from_numpy((old + trial).astype(np.float32)).bfloat16()
        head.weight[row].copy_(weights.to(device))
        actual, _ = native.measure(steps, head)
        return weights, statistics(trial, actual, constraints, focal), constraints.violations(actual)[1]

    _, base, _ = measure([])
    _, teacher, _ = measure(supported)
    if base["archive_bad"] != 2 or teacher["archive_bad"] != 0:
        raise ValueError("The archived base and original full update must retain their measured roles")
    response = np.min(signed_response[focal] / np.maximum(bounds[focal, None], .01), axis=0)
    rules = {"old_weight": np.argsort(-np.abs(old[supported]), kind="stable"),
             "update": np.argsort(-np.abs(change[supported]), kind="stable"),
             "focal_response": np.argsort(-response, kind="stable")}
    ablations, accepted = {}, []
    for rule, order in rules.items():
        ablations[rule] = []
        for count in settings["budgets"]:
            chosen = supported[order[:count]]
            weights, result, _ = measure(chosen)
            ablations[rule].append(result)
            if not result["archive_bad"]:
                accepted.append((result["coordinates"], result["l2"], rule, weights, sorted(chosen.tolist())))
        print("coordinate subset", rule,
              [(r["coordinates"], r["archive_bad"], [row["margin"] for row in r["focal"]]) for r in ablations[rule]],
              flush=True)
    history = []
    active = list(focal)
    for _ in range(settings["solver_rounds"]):
        fit_result = milp(np.ones(len(supported)), integrality=np.ones(len(supported)),
                          bounds=Bounds(0., 1.),
                          constraints=LinearConstraint(signed_response[active], bounds[active], np.inf),
                          options={"time_limit": settings["solver_seconds_per_round"], "mip_rel_gap": .015})
        item = {"status": int(fit_result.status), "message": fit_result.message, "active": len(active),
                "solver_lower_bound": getattr(fit_result, "mip_dual_bound", None),
                "solver_relative_gap": getattr(fit_result, "mip_gap", None)}
        history.append(item)
        if fit_result.x is None:
            break
        selected = fit_result.x > .5
        chosen = supported[selected]
        weights, actual, bad = measure(chosen)
        item.update(actual)
        print("minimum-support subset", item, flush=True)
        if not np.any(bad):
            accepted.append((actual["coordinates"], actual["l2"], "binary", weights, sorted(chosen.tolist())))
            break
        excluded = np.setdiff1d(np.flatnonzero(bad), np.asarray(active))
        if not len(excluded):
            break
        slack = bounds[excluded] - signed_response[excluded] @ selected
        indices = np.argsort(-slack, kind="stable")[:settings["max_added_per_round"]]
        active.extend(excluded[indices].tolist())
    result = {"pins": {str(LOCK): sha(LOCK)}, "published": False, "readout_row": row, "baseline": base,
              "original_full": teacher, "ablations": ablations, "binary": history, "capture": costs, "native_parity": parity}
    if accepted:
        count, _, rule, values, coords = min(accepted, key=lambda e: (e[0], e[1], e[2]))
        parent = b4 | {"models": b4["models"] | {prior.CHILD: incumbent}, "edited": [row]}
        with patch.multiple(prior, REPORT=archive.REPORT, WORK=WORK, LOCK=LOCK):
            audit = prior.publish(parent, ROLE, values[None, :], {"known_update_subset": True,
                                                                 "source_coordinates": count})
        result.update(published=True, chosen={"method": rule, "coordinates": coords}, physical=audit)
        result["pins"][str(MODEL)] = sha(MODEL)
    write_json(FIT, result)
    return result


def verify_model(device):
    proposal = prior.pinned(FIT)
    if not proposal["published"]:
        return False
    verify(MODEL, proposal["pins"][str(MODEL)])
    b4, _, _, _ = existing.layouts()
    row = proposal["readout_row"]
    with patch.multiple(joint, FIT=FIT, REQUIREMENTS=existing.REQUIREMENTS, VERIFIED=RELOAD, ROLE=ROLE), \
            patch.multiple(archive, WORK=WORK, LOCK=existing.REGISTRY):
        return joint.verify_joint(prior.pinned(joint.LOCK) | {"editable": [row]}, b4, device)["reload_pass"]


def free():
    exact = existing.exact
    with patch.multiple(exact.candidate, prior=prior, first=existing.first, LOCK=LOCK, FIT=FIT, RELOAD=RELOAD,
                        MODEL=MODEL, REQUIREMENTS=existing.REQUIREMENTS, ROLE=ROLE, CASE=existing.CASE,
                        layouts=existing.layouts), patch.multiple(exact, FREE=FREE, RAW=WORK / "free_exact_groups.raw.json"):
        return exact.run()["ready_for_public"]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("fit", "verify", "free"))
    cli.add_argument("--gpu", type=int, default=0)
    args = cli.parse_args()
    plan = freeze(args.gpu)
    torch.set_float32_matmul_precision("highest")
    if args.stage == "free":
        passed = free()
    else:
        with prior.gpu_lease(args.gpu) as device:
            passed = fit(plan, device)["published"] if args.stage == "fit" else verify_model(device)
    print("sparse comparison", args.stage, passed, flush=True)
    if not passed:
        raise SystemExit(2)
