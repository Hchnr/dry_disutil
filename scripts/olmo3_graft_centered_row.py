"""Remove mean background response while preserving the verified single-row graft."""

import argparse
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from scripts import olmo3_archive_branch_graft as graft
from scripts.ifeval_run import sha, verify, write_json


prior, native, rounded, discrete = graft.prior, graft.native, graft.rounded, graft.discrete
joint, archive = graft.joint, graft.archive
REPORT, WORK = graft.REPORT / "centered_row", graft.WORK / "centered_row"
LOCK, FIT, RELOAD, FREE = (REPORT / f"{name}.json" for name in ("protocol", "fit", "reloaded", "free"))
FREE_BASE = REPORT / "free_before_short_cost.json"
ROLE = "joint_b1_b4_causal_graft_centered"
MODEL = archive.REPORT / f"{ROLE}.json"
DELTA = graft.REPORT / "incumbent_delta.json"


def archive_layout():
    previous = prior.freeze()
    source = prior.pinned(graft.LOCK)
    negatives = graft.short_paths(source, previous)
    enriched = graft.keep_incumbent_successes(previous, negatives)
    selected = prior.pinned(graft.SCREEN)["selected"]
    compiled, batches, _ = graft.layouts(enriched, prior.pinned(joint.REQUIREMENTS), selected, negatives)
    return compiled, compiled | {"calibration": compiled["calibration"] + batches}, negatives


def freeze(gpu):
    if LOCK.exists():
        data = prior.pinned(LOCK)
        if data["gpu"] != gpu:
            raise ValueError("Keep the registered native layout on the same device")
        return data
    proof = prior.pinned(graft.FREE)
    rows = prior.pinned(DELTA)["rows"]
    if not (proof["ready_for_public"] and proof["short_negative_b1"]["kept_budget"] and len(rows) == 1):
        raise ValueError("Requires the single-row physically qualified causal graft")
    artifacts = (Path(__file__), Path(graft.__file__), Path(rounded.__file__), Path(discrete.__file__),
                 Path(native.__file__), graft.LOCK, graft.SCREEN, graft.FIT, graft.RELOAD, graft.FREE, graft.REQUIREMENTS,
                 DELTA, graft.MODEL, graft.parent.MODEL, prior.LOCK)
    data = {"pins": {str(path): sha(path) for path in artifacts}, "gpu": gpu, "token": rows[0]["token_id"],
            "excluded_background_cases": [graft.POSITIVE, graft.SHORT], "mean_logit_tolerance": .006,
            "max_delta_norm_multiple": 2.5, "max_outer_iterations": 10, "maximum_violations_per_round": 96,
            "alpha_limit": 5., "dual_iterations": 2400, "rounding_buffer": .0005, "max_grid_steps": 192,
            "scope": "Use existing archive only. Equal weight per program within B1/B4, excluding the two targeted "
                     "programs, and omit contexts where the edited token is the required action. Project the known "
                     "successful physical row update away from each layout's mean background state. Restore any "
                     "violated existing BF16 guards inside the projected subspace and audit actual snap."}
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, mode=0o700, exist_ok=True)
    write_json(LOCK, data)
    return data


def backgrounds(constraints, token, excluded):
    programs = defaultdict(list)
    for frame, state, desired in zip(constraints.frames, constraints.states, constraints.desired, strict=True):
        case = frame.key.removesuffix("::B1")
        if case not in excluded and desired != token:
            programs["B1" if frame.key.endswith("::B1") else "B4", case].append(state)
    families = {shape: [np.mean(v, axis=0) for (batch, _), v in programs.items() if batch == shape]
                for shape in ("B1", "B4")}
    if any(not states for states in families.values()):
        raise ValueError("Both native layouts must have unrelated fitted states")
    return np.stack([np.mean(v, axis=0) for v in families.values()]), {k: len(v) for k, v in families.items()}


@torch.inference_mode()
def fit(plan, device):
    if FIT.exists():
        return prior.pinned(FIT)
    _, compiled, _ = archive_layout()
    incumbent = prior.READ(graft.MODEL)
    network, _ = prior.model({"models": {graft.ROLE: incumbent}}, graft.ROLE, device)
    registered = prior.pinned(graft.REQUIREMENTS)
    all_ids = torch.tensor(registered["editable"], device=device)
    token = plan["token"]
    steps, frames, conflicts, capture = native.capture(network, compiled, all_ids, allow_conflicts=True)
    requirements = registered["positions"]
    if conflicts or [(f.key, f.offset, f.desired) for f in frames] != [(p["id"], p["offset"], p["desired"]) for p in requirements]:
        raise ValueError("The incumbent archive no longer matches the frozen floor list")
    frames = [replace(f, floor=r["floor"]) for f, r in zip(frames, requirements, strict=True)]
    head = network.lm_head
    parity = native.cache_agreement(steps, head)
    single = torch.tensor([token], device=device)
    constraints = native.Constraints(frames, single)
    before = native.measure(steps)[0]
    if parity["mismatching_logits"] or any(constraints.violations(before)[1]):
        raise ValueError("The known feasible incumbent must reproduce all native floor values")
    for step in steps:
        step.loaded_logits = None
    means, program_counts = backgrounds(constraints, token, plan["excluded_background_cases"])
    orthogonal, _, _ = np.linalg.svd(means.T, full_matrices=False)
    states = constraints.states
    projected_states = states - (states @ orthogonal) @ orthogonal.T
    oldrow = prior.head_rows(prior.READ(graft.parent.MODEL), [token]).double().numpy()
    current = head.weight.index_select(0, single).double().cpu().numpy()
    trained = current - oldrow
    trained_norm = float(np.linalg.norm(trained))
    center = oldrow + trained - (trained @ orthogonal) @ orthogonal.T
    budget = trained_norm * plan["max_delta_norm_multiple"]
    correction_radii = np.array([budget - np.linalg.norm(center - oldrow)])
    trace, active = [], {}
    center_scores = states @ center.T
    grid = rounded.bf16_grid()
    rows = torch.from_numpy(center.astype(np.float32)).bfloat16()
    accepted = False
    for step_number in range(plan["max_outer_iterations"] + 1):
        head.weight.index_copy_(0, single, rows.to(device))
        measured, _ = native.measure(steps, head)
        margins, bad = constraints.violations(measured)
        positions = sorted(np.flatnonzero(bad), key=lambda i: (margins[i] - constraints.floors[i], i))
        observed = rows.double().numpy() - oldrow
        response = (means @ observed.T).ravel()
        norm = float(np.linalg.norm(observed))
        detail = {"iteration": step_number, "violations": len(positions), "background_b1_b4": response.tolist(),
                  "l2_to_projection": norm, "active": len(active),
                  "examples": [constraints.detail(i, measured, margins) for i in positions[:5]]}
        trace.append(detail)
        print("graft centered row", detail, flush=True)
        if not positions:
            accepted = norm <= budget and np.max(np.abs(response)) <= plan["mean_logit_tolerance"]
            break
        if step_number == plan["max_outer_iterations"]:
            break
        for i in positions[:plan["maximum_violations_per_round"]]:
            rounded.add_active(grid, center_scores, measured, plan, constraints, correction_radii, i, active)
        correction, detail["solve"] = rounded.solve_ball(projected_states, active, correction_radii, plan)
        if detail["solve"]["max_primal_residual"] > .005:
            break
        rows, detail["snap"] = discrete.repair_snap(grid, center, center + correction, states, active,
                                                    correction_radii, plan["max_grid_steps"])
    result = {"pins": {str(LOCK): sha(LOCK), str(graft.REQUIREMENTS): sha(graft.REQUIREMENTS)}, "published": False,
              "trace": trace, "positions": len(frames), "head_parity": parity, "capture": capture,
              "incumbent_l2_to_projection": trained_norm, "program_counts": program_counts,
              "incumbent_background_b1_b4": (means @ trained.T).ravel().tolist()}
    if accepted:
        values = prior.head_rows(incumbent, registered["editable"])
        values[registered["editable"].index(token)] = rows[0]
        with patch.multiple(prior, REPORT=archive.REPORT, WORK=WORK, LOCK=LOCK):
            result["physical_audit"] = prior.publish(prior.freeze() | {"edited": registered["editable"]}, ROLE, values,
                                                     {"single_row_centered": True, "new_teacher_rollouts": 0})
        result["published"] = True
        result["pins"][str(MODEL)] = sha(MODEL)
    write_json(FIT, result)
    return result


def validate(device, stage):
    proposal = prior.pinned(FIT)
    verify(MODEL, proposal["pins"][str(MODEL)])
    compiled, _, negatives = archive_layout()
    editable = prior.pinned(graft.REQUIREMENTS)["editable"]
    if stage == "free" and FREE.exists():
        return prior.pinned(FREE)["ready_for_public"]
    with patch.multiple(joint, FIT=FIT, REQUIREMENTS=graft.REQUIREMENTS, VERIFIED=RELOAD, FREE=FREE_BASE, ROLE=ROLE), \
            patch.object(archive, "WORK", WORK):
        if stage == "verify":
            return joint.verify_joint(prior.pinned(joint.LOCK) | {"editable": editable}, compiled, device)["reload_pass"]
        receipt = joint.free_joint(compiled, device)
    case = next(row for row in prior.pinned(archive.LOCK)["cases"] if row["id"] == graft.SHORT)
    net, tokenizer = prior.model({"models": {ROLE: prior.READ(MODEL)}}, ROLE, device)
    output, = prior.OLD.generate(net, tokenizer, [case], compiled | {"batch": 1})
    short = output["terminal"] in compiled["stops"] and len(graft.tokens_of(output)) <= len(negatives[1]["tokens"])
    readiness = receipt["ready_for_public"] and short and all(
        receipt[b]["exact_registered_paths"] == receipt[b]["registered_paths"] for b in ("B1", "B4"))
    receipt = receipt | {"pins": receipt["pins"] | {str(FREE_BASE): sha(FREE_BASE)},
                         "short_negative_b1": {"kept": short, "tokens": len(graft.tokens_of(output))},
                         "ready_for_public": readiness}
    write_json(FREE, receipt)
    return receipt["ready_for_public"]


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("fit", "verify", "free"))
    cli.add_argument("--gpu", type=int, default=0)
    args = cli.parse_args()
    plan = freeze(args.gpu)
    with prior.gpu_lease(args.gpu) as device:
        accepted = fit(plan, device)["published"] if args.stage == "fit" else validate(device, args.stage)
    print("graft centered row", args.stage, accepted, flush=True)
    if not accepted:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
