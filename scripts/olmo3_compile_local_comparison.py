"""Compile a matched local comparison repair and protect the previously verified archive."""

import argparse
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import torch

from scripts import audit_olmo3_graft_semantic_releases as source
from scripts import eval_olmo3_alternate_zone_archive_groups as exact
from scripts.ifeval_run import sha, verify, write_json


first, prior = source.graft, source.prior
archive, native, joint = first.archive, first.native, first.joint
REPORT = source.REPORT / "physical_comparison"
WORK = first.WORK / "local_comparison"
LOCK, REGISTRY, REQUIREMENTS, FIT, RELOAD, FREE = (
    REPORT / f"{name}.json" for name in ("protocol", "registry", "requirements", "fit", "reloaded", "free"))
ROLE, CASE = "joint_b1_b4_local_comparison", "prompt-invariance-inventory-1"
MODEL = archive.REPORT / f"{ROLE}.json"


def qualified_releases():
    runs = [row for row in prior.pinned(source.OUTCOME)["results"] if row["id"] == CASE]
    chosen = {}
    for run in runs:
        repair = run["alternatives"]["repair"]["tries"][0]
        foil = run["alternatives"]["foil"]["tries"][0]
        if not repair["strict"] or foil["strict"] or run["native"]["strict"]:
            continue
        accepted, control = repair["forced_steps"], foil["forced_steps"]
        if len(accepted) != 1 or len(control) != 1:
            continue
        event, different = accepted[0], control[0]
        if any(event[key] != different[key] for key in ("offset", "native")) or event["chosen"] == different["chosen"]:
            continue
        chosen[run["shape"]] = (repair, run["native"], event)
    return chosen


def freeze(gpu):
    if LOCK.exists():
        registered = prior.pinned(LOCK)
        if registered["gpu"] != gpu:
            raise ValueError("Use the registered physical comparison device")
        return registered
    evidence = qualified_releases()
    if set(evidence) != {1, 4}:
        raise ValueError("The same semantic comparison must pass both shapes with a one-action matched failed foil")
    _, _, a = evidence[1]
    _, _, b = evidence[4]
    if (a["chosen"], a["native"]) != (b["chosen"], b["native"]):
        raise ValueError("The two shapes must share the intended semantic comparison")
    cases = prior.pinned(archive.LOCK)["cases"]
    local = {row["id"]: row for row in prior.READ(source.panel.CASES)}
    added = evidence[4][0]["batch_ids"]
    if set(added) & {row["id"] for row in cases}:
        raise ValueError("Local candidate overlaps a previously registered archive ID")
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, mode=0o700, exist_ok=True)
    write_json(REGISTRY, {"pins": {str(p): sha(p) for p in (archive.LOCK, source.panel.CASES, source.OUTCOME)},
                          "cases": cases + [local[key] for key in added]})
    files = (Path(__file__), Path(native.__file__), Path(exact.__file__), source.OUTCOME, source.LOCK, REGISTRY,
             first.FIT, first.FREE, first.RELOAD, first.MODEL, first.REQUIREMENTS, first.LOCK, first.SCREEN)
    plan = {"pins": {str(path): sha(path) for path in files}, "gpu": gpu, "cap": 128,
            "row_support_by_size": [[a["native"]], [a["chosen"]], sorted((a["native"], a["chosen"]))],
            "row_radius_tiers": (.02, .04, .08), "max_active_rounds": 8, "max_positions_per_round": 80,
            "rounding_buffer": .0005, "alpha_limit": .05, "dual_iterations": 2400,
            "max_adjacent_moves_per_row": 192,
            "scope": "Preserve every prior BF16 decision floor and the short negative. A verified local semantic "
                     "repair and equal-dose failed foil label both new geometry trajectories. Try the native "
                     "winner row alone, then the desired row alone, then both. No solver may read new test inputs."}
    write_json(LOCK, plan)
    return plan


def layouts():
    previous = prior.freeze()
    controls = first.short_paths(prior.pinned(first.LOCK), previous)
    protected = first.keep_incumbent_successes(previous, controls)
    compiled, _, _ = first.layouts(protected, prior.pinned(joint.REQUIREMENTS),
                                   prior.pinned(first.SCREEN)["selected"], controls)
    original = prior.pinned(first.REQUIREMENTS)
    evidence = qualified_releases()
    lookup = {row["id"]: row for row in prior.pinned(REGISTRY)["cases"]}
    focal_4, source_4, _ = evidence[4]
    focal_1, _, _ = evidence[1]
    b4 = []
    for row in source_4["batch_rows"]:
        key = row["id"]
        if lookup[key]["input_ids"] != row["input_ids"]:
            raise ValueError("A local proof changed the actual batch geometry")
        tokens = focal_4["tokens"] if key == CASE else row["tokens"] if row["strict"] else []
        b4.append({"id": key, "input_ids": row["input_ids"], "kind": "preserve" if tokens else "filler",
                   "target": tokens})
    if ([row["id"] for row in b4] != focal_4["batch_ids"] or
            focal_1["input_ids"] != lookup[CASE]["input_ids"] or focal_1["batch_ids"] != [CASE]):
        raise ValueError("The local source batches or physical prompts changed")
    b1 = {"id": f"{CASE}::B1", "input_ids": focal_1["input_ids"], "kind": "preserve", "target": focal_1["tokens"]}
    selections = [*original["b1_selected"], {"id": CASE, "tokens": focal_1["tokens"]}]
    return (compiled | {"calibration": [*compiled["calibration"], {"cohort": "local_comparison_B4", "rows": b4}]},
            [*original["b1_batches"], {"cohort": "local_comparison_B1", "rows": [b1]}], selections, lookup)


@torch.inference_mode()
def fit(plan, device):
    if FIT.exists():
        return prior.pinned(FIT)
    b4, b1, selected, _ = layouts()
    original = prior.pinned(first.REQUIREMENTS)
    full = b4 | {"calibration": [*b4["calibration"], *b1]}
    old = {(row["id"], row["offset"], row["desired"]): row for row in original["positions"]}
    incumbent = prior.READ(first.MODEL)
    net, _ = prior.model({"models": {first.ROLE: incumbent}}, first.ROLE, device)
    trials = []
    for editable in plan["row_support_by_size"]:
        ids = torch.tensor(editable, device=device)
        saved = net.lm_head.weight.index_select(0, ids)
        new_only = full | {"calibration": [b4["calibration"][-1], b1[-1]]}
        _, _, conflicts, _ = native.capture(net, new_only, ids, allow_conflicts=True)
        trial = {"editable": editable, "new_immutable_conflicts": conflicts}
        trials.append(trial)
        if conflicts:
            continue
        steps, frames, conflicts, captures = native.capture(net, full, ids, allow_conflicts=True)
        trial.update(capture=captures, conflicts=conflicts)
        if conflicts:
            continue
        keys = [(f.key, f.offset, f.desired) for f in frames]
        if not old.keys() <= set(keys) or len(set(keys)) != len(keys):
            raise ValueError("The new route changed a previously protected archived action")
        records = [old.get(key, {"id": f.key, "offset": f.offset, "desired": f.desired, "floor": f.floor})
                   for f, key in zip(frames, keys, strict=True)]
        frames = [replace(f, floor=row["floor"]) for f, row in zip(frames, records, strict=True)]
        parity = native.cache_agreement(steps, net.lm_head)
        if parity["mismatching_logits"]:
            raise ValueError("The cached native head changed before applying the candidate")
        measured, _ = native.measure(steps)
        for step in steps:
            step.loaded_logits = None
        weights = saved.double().cpu().numpy()
        guarded = prior.head_rows(b4["models"][prior.CHILD], editable).double().numpy()
        constraints = native.Constraints(frames, ids)
        fitted, trace = first.optimize(plan, constraints, measured, net, steps, ids, weights, guarded,
                                       b4["settings"]["row_relative_limit"])
        net.lm_head.weight.index_copy_(0, ids, saved)
        trial.update(parity=parity, trace=trace)
        if fitted is None:
            del steps, frames, constraints
            continue
        write_json(REQUIREMENTS, {"pins": {str(LOCK): sha(LOCK), str(first.REQUIREMENTS): sha(first.REQUIREMENTS)},
                                  "positions": records, "b1_batches": b1, "b1_selected": selected,
                                  "editable": editable, "preserved_positions": len(old)})
        physical = b4 | {"edited": editable, "models": b4["models"] | {prior.CHILD: incumbent}}
        with patch.multiple(prior, REPORT=archive.REPORT, WORK=WORK, LOCK=LOCK):
            audit = prior.publish(physical, ROLE, fitted, {"causal_local_semantic_repair": CASE,
                                                           "new_teacher_rollouts": 0})
        result = {"pins": {str(p): sha(p) for p in (LOCK, REQUIREMENTS, MODEL)}, "published": True,
                  "trials": trials, "audit": audit, "positions": len(records), "preserved_positions": len(old)}
        write_json(FIT, result)
        return result
    result = {"pins": {str(LOCK): sha(LOCK)}, "published": False, "trials": trials}
    write_json(FIT, result)
    return result


@torch.inference_mode()
def verify_reloaded(device):
    proposal = prior.pinned(FIT)
    if not proposal["published"]:
        return False
    verify(MODEL, proposal["pins"][str(MODEL)])
    b4, _, _, _ = layouts()
    requirement = prior.pinned(REQUIREMENTS)
    with patch.multiple(joint, FIT=FIT, REQUIREMENTS=REQUIREMENTS, VERIFIED=RELOAD, ROLE=ROLE), \
            patch.multiple(archive, WORK=WORK, LOCK=REGISTRY):
        return joint.verify_joint(prior.pinned(joint.LOCK) | {"editable": requirement["editable"]},
                                  b4, device)["reload_pass"]


def free():
    with patch.multiple(exact.candidate, prior=prior, first=first, LOCK=LOCK, FIT=FIT, RELOAD=RELOAD,
                        MODEL=MODEL, REQUIREMENTS=REQUIREMENTS, ROLE=ROLE, CASE=CASE, layouts=layouts), \
            patch.multiple(exact, FREE=FREE, RAW=WORK / "free_exact_groups.raw.json"):
        return exact.run()["ready_for_public"]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("fit", "verify", "free"))
    cli.add_argument("--gpu", type=int, default=0)
    args = cli.parse_args()
    protocol = freeze(args.gpu)
    torch.set_float32_matmul_precision("highest")
    if args.stage == "free":
        passed = free()
    else:
        with prior.gpu_lease(args.gpu) as device:
            passed = fit(protocol, device)["published"] if args.stage == "fit" else verify_reloaded(device)
    print("local semantic comparison", args.stage, passed, flush=True)
    if not passed:
        raise SystemExit(2)
