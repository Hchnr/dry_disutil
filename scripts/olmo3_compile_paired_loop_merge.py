"""Merge an ordered-loop repair while pinning the matched forward-context scores."""

import argparse
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from scripts import audit_olmo3_ordered_loop_refitted_source as source
from scripts import olmo3_native_margin_fit as native
from scripts.ifeval_run import sha, verify, write_json


prior, parent = source.prior, source.parent
original = parent.existing
archive, joint, exact = original.archive, original.joint, original.exact
rounded, discrete = parent.rounded, parent.discrete
REPORT, WORK = source.REPORT, parent.WORK / "paired_loop_merge"
LOCK, REGISTRY, REQUIREMENTS, FIT, RELOAD, FREE = (
    REPORT / f"{n}.json" for n in ("protocol", "registry", "requirements", "fit", "reloaded", "free"))
ROLE = "joint_b1_b4_paired_loop_merge"
MODEL = archive.REPORT / f"{ROLE}.json"


def freeze(gpu):
    if LOCK.exists():
        plan = prior.pinned(LOCK)
        if plan["gpu"] != gpu:
            raise ValueError("Use the registered fit and reload device")
        return plan
    data = prior.pinned(source.OUTCOME)
    source_plan = prior.pinned(source.LOCK)
    cases = prior.pinned(original.REGISTRY)["cases"]
    seen = {r["id"]: r for r in cases}
    for shape in data["stages"].values():
        for record in shape.values():
            for case in record["cases"]:
                earlier = seen.setdefault(case["id"], case)
                if earlier["input_ids"] != case["input_ids"] or earlier["tests"] != case["tests"]:
                    raise ValueError("A repeated program ID changed its native prompt or tests")
    paths = (Path(__file__), Path(rounded.__file__), Path(discrete.__file__), source.LOCK, source.OUTCOME,
             parent.MODEL, parent.FREE, parent.RELOAD, parent.FIT, original.REQUIREMENTS, original.REGISTRY)
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
    write_json(REGISTRY, {"pins": {str(p): sha(p) for p in (source.OUTCOME, original.REGISTRY)},
                          "cases": list(seen.values())})
    plan = {"pins": {str(p): sha(p) for p in (*paths, REGISTRY)},
            "gpu": gpu, "cap": 128, "case": source_plan["ordered"], "forward": source_plan["forward"],
            "token": source_plan["token"], "relative_radii": [.015, .03, .05, .075], "max_rounds": 7,
            "max_active": 64, "rounding_buffer": .0005, "alpha_limit": .25, "dual_iterations": 2500,
            "snap_moves": 192,
            "scope": "Preserve the qualified 16-coordinate parent in both exact archives and the naturally "
                     "correct forward twin in both geometries. Fit one additional output row from the "
                     "verified ordered-loop branch. Compare free margin-only fitting to matching the "
                     "original BF16 score of this very row in both forward twin caches. Only publish "
                     "the latter. No prospective assessment prompt or outcome enters the fit."}
    write_json(LOCK, plan)
    return plan


def layouts():
    b4, b1, selected, _ = original.layouts()
    plan = prior.pinned(LOCK)
    data = prior.pinned(source.OUTCOME)["stages"]
    lookup = {row["id"]: row for row in prior.pinned(REGISTRY)["cases"]}
    groups = {key: [] for key in ("B4", "B1")}
    for key, pair in data.items():
        for meaning, record in pair.items():
            baseline = record["baseline"]
            focal = record.get("release", baseline)
            rows = []
            for native_row in baseline["batch_rows"]:
                name = native_row["id"]
                if name == focal["id"]:
                    target = focal["tokens"]
                elif native_row["strict"]:
                    target = native_row["tokens"]
                else:
                    target = []
                case = lookup[name]
                if case["input_ids"] != native_row["input_ids"]:
                    raise ValueError("One protected group changed input tokens")
                rows.append({"id": f"{name}::B1" if key == "B1" else name, "input_ids": case["input_ids"],
                             "kind": "preserve" if target else "filler", "target": target})
            expected = focal["batch_ids"]
            if [r["id"].removesuffix("::B1") for r in rows] != expected:
                raise ValueError("The original group roster was not preserved exactly")
            groups[key].append({"cohort": f"paired_loop_{key}_{meaning}", "rows": rows})
            if key == "B1":
                selected.append({"id": focal["id"], "tokens": focal["tokens"]})
    return b4 | {"calibration": [*b4["calibration"], *groups["B4"]]}, [*b1, *groups["B1"]], selected, lookup


def protected_indices(plan, constraints):
    refs = prior.pinned(source.LOCK)["references"]
    target = {(plan["forward"], refs["B4"]["offset"]), (f"{plan['forward']}::B1", refs["B1"]["offset"])}
    hits = [i for i, f in enumerate(constraints.frames) if (f.key, f.offset) in target]
    if len(hits) != 2:
        raise ValueError("Both matched forward positions must appear in the true captured layout")
    return hits


def row_option(net, steps, constraints, baseline, old, sites, plan, preserve_scores):
    rng = rounded.bf16_grid()
    states = constraints.states
    old_scores = states @ old.T
    ids = torch.tensor([plan["token"]], device=net.device)
    want = baseline[sites, 0]
    reports, best = [], None
    for scale in plan["relative_radii"]:
        radius = scale * np.linalg.norm(old, axis=1)
        active = {}
        if preserve_scores:
            for i, logit in zip(sites, want, strict=True):
                for sign in (-1, 1):
                    limit = rounded.threshold(rng, logit, sign, plan["rounding_buffer"])
                    active[i, 0, sign] = float(sign * (limit - old_scores[i, 0]))
        proposed = torch.from_numpy(old.astype(np.float32)).bfloat16()
        for iteration in range(plan["max_rounds"]):
            net.lm_head.weight.index_copy_(0, ids, proposed.to(net.device))
            measured, moved = native.measure(steps, net.lm_head, edited=ids)
            margins, bad = constraints.violations(measured)
            protections = moved[sites, 0]
            norm = float(np.linalg.norm(proposed.double().numpy() - old) / np.linalg.norm(old))
            trace = {"radius_tier": scale, "round": iteration, "bad": int(np.count_nonzero(bad)),
                     "forward": protections.tolist(), "relative_l2": norm}
            reports.append(trace)
            if not np.any(bad) and norm <= scale and (not preserve_scores or np.array_equal(protections, want)):
                best = proposed
                break
            if iteration == plan["max_rounds"] - 1:
                break
            ids_bad = sorted(np.flatnonzero(bad), key=lambda i: (margins[i] - constraints.floors[i], int(i)))
            for i in ids_bad[:plan["max_active"]]:
                rounded.add_active(rng, old_scores, measured, plan, constraints, radius, i, active)
            if preserve_scores:
                for i, value, desired in zip(sites, protections, want, strict=True):
                    if value != desired:
                        sign = 1 if value < desired else -1
                        key = (i, 0, sign)
                        active[key] += plan["rounding_buffer"]
            if not active:
                break
            correction, solve = rounded.solve_ball(states, active, radius, plan)
            trace["continuous"] = solve
            if solve["max_primal_residual"] > .005:
                break
            proposed, trace["snap"] = discrete.repair_snap(rng, old, old + correction, states,
                                                           active, radius, plan["snap_moves"])
        if best is not None:
            break
    return best, reports


@torch.inference_mode()
def fit(plan, device):
    if FIT.exists():
        return prior.pinned(FIT)
    anchor = prior.READ(parent.MODEL)
    model, _ = prior.model({"models": {parent.ROLE: anchor}}, parent.ROLE, device)
    b4, b1, selected, _ = layouts()
    hybrid = b4 | {"calibration": [*b4["calibration"], *b1]}
    edit = torch.tensor([plan["token"]], device=device)
    steps, frames, conflicts, costs = native.capture(model, hybrid, edit, allow_conflicts=True)
    if conflicts:
        raise ValueError(f"The registered parent cannot realize the fixed archive with this single row: {conflicts[:3]}")
    old = {(r["id"], r["offset"], r["desired"]): r for r in prior.pinned(original.REQUIREMENTS)["positions"]}
    keys = [(f.key, f.offset, f.desired) for f in frames]
    if len(set(keys)) != len(keys) or not old.keys() <= set(keys):
        raise ValueError("The original parent archive changed during the paired merge")
    saved = [old.get(k, {"id": f.key, "offset": f.offset, "desired": f.desired, "floor": f.floor})
             for k, f in zip(keys, frames, strict=True)]
    frames = [replace(f, floor=r["floor"]) for f, r in zip(frames, saved, strict=True)]
    constraints = native.Constraints(frames, edit)
    parity = native.cache_agreement(steps, model.lm_head)
    if parity["mismatching_logits"]:
        raise ValueError("Native cached head failed the bitwise A/A")
    base, moved = native.measure(steps, edited=edit)
    for step in steps:
        step.loaded_logits = None
    sites = protected_indices(plan, constraints)
    expected = moved[sites, 0].tolist()
    unaltered = model.lm_head.weight.index_select(0, edit)
    raw = unaltered.double().cpu().numpy()
    _, free_traces = row_option(model, steps, constraints, moved, raw, sites, plan, False)
    model.lm_head.weight.index_copy_(0, edit, unaltered)
    weights, paired = row_option(model, steps, constraints, moved, raw, sites, plan, True)
    result = {"pins": {str(LOCK): sha(LOCK)}, "published": False, "capture": costs, "native_parity": parity,
              "positions": len(saved), "previous_positions": len(old), "forward_scores": expected,
              "unpaired_trace": free_traces, "paired_trace": paired}
    if weights is not None:
        write_json(REQUIREMENTS, {"pins": {str(LOCK): sha(LOCK), str(original.REQUIREMENTS): sha(original.REQUIREMENTS)},
                                  "positions": saved, "b1_batches": b1, "b1_selected": selected,
                                  "editable": [plan["token"]], "previous_positions": len(old)})
        publish_plan = b4 | {"models": b4["models"] | {prior.CHILD: anchor}, "edited": [plan["token"]]}
        with patch.multiple(prior, REPORT=archive.REPORT, WORK=WORK, LOCK=LOCK):
            physical = prior.publish(publish_plan, ROLE, weights, {"paired_forward_score_guard": True,
                                                                   "added_target": plan["case"]})
        result.update(published=True, physical=physical)
        result["pins"].update({str(path): sha(path) for path in (REQUIREMENTS, MODEL)})
    write_json(FIT, result)
    print("ordered paired fit", result["published"], len(saved), "native initial violations",
          int(np.count_nonzero(constraints.violations(base)[1])),
          "margin-only", free_traces[-1:], "paired", paired[-1:], flush=True)
    return result


@torch.inference_mode()
def verify_reloaded(plan, device):
    proposal = prior.pinned(FIT)
    if not proposal["published"]:
        return False
    verify(MODEL, proposal["pins"][str(MODEL)])
    b4, b1, _, _ = layouts()
    with patch.multiple(joint, FIT=FIT, REQUIREMENTS=REQUIREMENTS, VERIFIED=RELOAD, ROLE=ROLE), \
            patch.multiple(archive, WORK=WORK, LOCK=REGISTRY):
        result = joint.verify_joint(prior.pinned(joint.LOCK) | {"editable": [plan["token"]]}, b4, device)
    if not result["reload_pass"]:
        return False
    if "paired_scores_match" not in result:
        cold, _ = prior.model({"models": {ROLE: prior.READ(MODEL)}}, ROLE, device)
        twins = [row for row in [*b4["calibration"], *b1] if row["cohort"].startswith("paired_loop_")
                 and row["cohort"].endswith("_forward")]
        ids = torch.tensor([plan["token"]], device=device)
        steps, frames, conflicts, _ = native.capture(cold, b4 | {"calibration": twins}, ids, allow_conflicts=True)
        if conflicts:
            raise ValueError("The focused reload changed an immutable forward winner")
        sites = protected_indices(plan, native.Constraints(frames, ids))
        _, shifted = native.measure(steps, edited=ids)
        actual = shifted[sites, 0].tolist()
        result = result | {"paired_forward_scores": actual, "paired_scores_match": actual == proposal["forward_scores"]}
        write_json(RELOAD, result)
    return result["paired_scores_match"]


def free():
    if not prior.pinned(RELOAD).get("paired_scores_match"):
        raise ValueError("The two protected scores must survive cold reload before free execution")
    with patch.multiple(exact.candidate, prior=prior, first=original.first, LOCK=LOCK, FIT=FIT, RELOAD=RELOAD,
                        MODEL=MODEL, REQUIREMENTS=REQUIREMENTS, ROLE=ROLE, CASE=prior.pinned(LOCK)["case"],
                        layouts=layouts), patch.multiple(exact, FREE=FREE, RAW=WORK / "exact_free.json"):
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
            passed = fit(plan, device)["published"] if args.stage == "fit" else verify_reloaded(plan, device)
    print("paired loop merge", args.stage, passed, flush=True)
    if not passed:
        raise SystemExit(2)
