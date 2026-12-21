"""Compile a verified second native donor program into the deployed graft."""

import argparse
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from scripts import olmo3_archive_branch_graft as first
from scripts.ifeval_run import sha, verify, write_json


prior, archive, native, joint = first.prior, first.archive, first.native, first.joint
REPORT, WORK = first.REPORT / "second_archive", first.WORK / "second_archive"
LOCK, REQUIREMENTS, FIT, RELOAD, FREE = (REPORT / f"{f}.json" for f in (
    "protocol", "requirements", "fit", "reloaded", "free"))
ROLE = "joint_b1_b4_second_archive_graft"
MODEL = archive.REPORT / f"{ROLE}.json"
CASE, CAP = first.SHORT, 128


def freeze(gpu, evidence):
    if LOCK.exists():
        plan = prior.pinned(LOCK)
        if (gpu, str(evidence)) != (plan["gpu"], plan["evidence"]):
            raise ValueError("Keep the frozen native device and donor evidence")
        return plan
    source = prior.pinned(evidence)
    old = prior.pinned(first.FREE)
    if not (old["ready_for_public"] and old["short_negative_b1"]["kept_budget"] and
            prior.pinned(first.RELOAD)["reload_pass"]):
        raise ValueError("The deployed graft must have qualified before replacing an old cost-only path")
    paths = [r for r in source["paths"] if r["id"] == CASE and r["strict"]]
    if sorted(path["shape"] for path in paths) != [1, 4] or any(len(path["tokens"]) > CAP or
                                                               len(path["forced_steps"]) > 1 for path in paths):
        raise ValueError("Use the verified strict donor paths in both layouts within the frozen dose and budget")
    files = (Path(__file__), Path(first.__file__), Path(native.__file__), Path(joint.__file__), evidence,
             first.MODEL, first.LOCK, first.SCREEN, first.RELOAD, first.FREE, first.FIT, first.REQUIREMENTS)
    plan = {"pins": {str(path): sha(path) for path in files}, "gpu": gpu, "evidence": str(evidence),
            "row_radius_tiers": (.02, .08, .15), "max_active_rounds": 8, "max_positions_per_round": 128,
            "rounding_buffer": .0005, "alpha_limit": .05, "dual_iterations": 2400, "max_adjacent_moves_per_row": 160,
            "max_extra_rows": 4, "cap": CAP, "positive": CASE,
            "scope": "Keep all existing strict programs and original native obligations except the two known "
                     "short-but-incorrect archive paths for this case. Replace those with valid executed donor "
                     "targets, including natural EOS. Add rows only when immutable donor conflicts require them. "
                     "Read no public outputs or new evaluation examples in fit."}
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, mode=0o700, exist_ok=True)
    write_json(LOCK, plan)
    return plan


def compile_layout(plan):
    previous = prior.freeze()
    old = prior.pinned(first.REQUIREMENTS)
    controls = first.short_paths(prior.pinned(first.LOCK), previous)
    protected = first.keep_incumbent_successes(previous, controls)
    compiled, _, _ = first.layouts(protected, prior.pinned(joint.REQUIREMENTS), prior.pinned(first.SCREEN)["selected"], controls)
    donors = {path["shape"]: path for path in prior.pinned(Path(plan["evidence"]))["paths"]
              if path["id"] == CASE and path["strict"]}
    case = next(r for r in prior.pinned(archive.LOCK)["cases"] if r["id"] == CASE)
    current_batches = compiled["calibration"]
    first_batch = next(batch for batch in current_batches if any(row["id"] == CASE for row in batch["rows"]))
    if (donors[4]["batch_ids"] != [row["id"] for row in first_batch["rows"]] or donors[1]["batch_ids"] != [CASE] or
            any(path["input_ids"] != case["input_ids"] for path in donors.values())):
        raise ValueError("The certified donor paths require the same prompts and real B4 geometry as the archived guards")
    key_b1 = f"{CASE}::B1"
    b4 = [{**batch, "rows": [r | {"kind": "preserve", "target": donors[4]["tokens"]}
                              if r["id"] == CASE else r for r in batch["rows"]]} for batch in current_batches]
    b1 = [{**batch, "rows": [r | {"kind": "preserve", "target": donors[1]["tokens"]}
                              if r["id"] == key_b1 else r for r in batch["rows"]]} for batch in old["b1_batches"]]
    selected = [*old["b1_selected"], {"id": CASE, "tokens": donors[1]["tokens"]}]
    return compiled | {"calibration": b4}, b1, selected, donors, case


@torch.inference_mode()
def fit(plan, device):
    if FIT.exists():
        return prior.pinned(FIT)
    previous, b1, selected, donors, case = compile_layout(plan)
    model = prior.READ(first.MODEL)
    net, tokenizer = prior.model({"models": {first.ROLE: model}}, first.ROLE, device)
    for path in donors.values():
        score = prior.OLD.score(case, tokenizer, case["input_ids"], path["tokens"], set(previous["stops"]))
        if not score["strict"] or first.tokens_of(score) != path["tokens"]:
            raise ValueError("The accepted donor path must pass the physical model tokenizer's test and EOS check")
    full = previous | {"calibration": previous["calibration"] + b1}
    affected = [batch for batch in full["calibration"] if any(r["id"] in {CASE, f"{CASE}::B1"} for r in batch["rows"])]
    old = prior.pinned(first.REQUIREMENTS)
    editable = list(old["editable"])
    original_count = len(editable)
    screen = []
    result = {"pins": {str(LOCK): sha(LOCK)}, "published": False}
    for _ in range(plan["max_extra_rows"] + 1):
        ids = torch.tensor(editable, device=device)
        _, _, blockers, costs = native.capture(net, full | {"calibration": affected}, ids, allow_conflicts=True)
        screen.append({"editable": editable, "blockers": blockers, "capture": costs})
        if not blockers:
            break
        if any(row["id"] not in {CASE, f"{CASE}::B1"} for row in blockers):
            raise ValueError("The verified incumbent has a new immutable blocker on an unrelated archived row")
        remaining = plan["max_extra_rows"] + original_count - len(editable)
        extras = first.choose_extras(blockers, editable, previous["stops"], min(1, remaining))
        if not extras:
            result.update(screen=screen, failure="The verified donor path still needs uneditable actions")
            write_json(FIT, result)
            return result
        editable = sorted(set(editable) | set(extras))
    steps, frames, left, costs = native.capture(net, full, ids, allow_conflicts=True)
    if left:
        raise ValueError("Combined replay has an unregistered immutable conflict")
    discarded = {CASE, f"{CASE}::B1"}
    keep = {(r["id"], r["offset"], r["desired"]): r for r in old["positions"] if r["id"] not in discarded}
    actual = {(f.key, f.offset, f.desired) for f in frames}
    if not keep.keys() <= actual or len(actual) != len(frames):
        raise ValueError("The revised archive changed a previously protected unrelated decision")
    records = [keep.get((f.key, f.offset, f.desired), {"id": f.key, "offset": f.offset, "desired": f.desired,
                                                        "floor": f.floor}) for f in frames]
    write_json(REQUIREMENTS, {"pins": {str(LOCK): sha(LOCK), str(first.REQUIREMENTS): sha(first.REQUIREMENTS)},
                              "positions": records, "b1_batches": b1, "b1_selected": selected, "editable": editable,
                              "retained_prior_positions": len(keep), "removed_wrong_positions": len(old["positions"]) - len(keep)})
    frames = [replace(frame, floor=row["floor"]) for frame, row in zip(frames, records, strict=True)]
    parity = native.cache_agreement(steps, net.lm_head)
    if parity["mismatching_logits"]:
        raise ValueError("Native BF16 replay failed the same-head A/A check")
    initial, _ = native.measure(steps)
    for step in steps:
        step.loaded_logits = None
    constraints = native.Constraints(frames, ids)
    incumbent = net.lm_head.weight.index_select(0, ids).double().cpu().numpy()
    guarded = prior.head_rows(previous["models"][prior.CHILD], editable).double().numpy()
    proposal, trace = first.optimize(plan, constraints, initial, net, steps, ids, incumbent, guarded,
                                     previous["settings"]["row_relative_limit"])
    result.update(screen=screen, trace=trace, capture=costs, native_parity=parity, positions=len(records))
    result["pins"][str(REQUIREMENTS)] = sha(REQUIREMENTS)
    if proposal is not None:
        with patch.multiple(prior, REPORT=archive.REPORT, WORK=WORK, LOCK=LOCK):
            audit = prior.publish(previous | {"edited": editable}, ROLE, proposal,
                                  {"compiled_archive_donor": CASE, "new_teacher_rollouts": 0})
        result.update(published=True, physical_audit=audit)
        result["pins"][str(MODEL)] = sha(MODEL)
    write_json(FIT, result)
    return result


def validate(plan, device, stage):
    result = prior.pinned(FIT)
    if not result["published"]:
        return False
    verify(MODEL, result["pins"][str(MODEL)])
    compiled, _, _, _, _ = compile_layout(plan)
    requirement = prior.pinned(REQUIREMENTS)
    if stage == "free" and FREE.exists():
        return prior.pinned(FREE)["ready_for_public"]
    partial = WORK / "free_before_donor_cost.json"
    with patch.multiple(joint, FIT=FIT, REQUIREMENTS=REQUIREMENTS, VERIFIED=RELOAD, FREE=partial, ROLE=ROLE), \
            patch.object(archive, "WORK", WORK):
        if stage == "verify":
            return joint.verify_joint(prior.pinned(joint.LOCK) | {"editable": requirement["editable"]},
                                      compiled, device)["reload_pass"]
        receipt = joint.free_joint(compiled, device)
    rows = prior.READ(WORK / "joint_free.json")
    verify(WORK / "joint_free.json", receipt["raw_sha256"])
    focal = {layout: next(r for r in rows[layout] if r["id"] == CASE) for layout in ("B1", "B4")}
    costs = {layout: len(first.tokens_of(row)) for layout, row in focal.items()}
    gate = receipt["ready_for_public"] and max(costs.values()) <= CAP and all(
        focal[b]["strict"] and receipt[b]["exact_registered_paths"] == receipt[b]["registered_paths"] for b in focal)
    receipt = receipt | {"pins": receipt["pins"] | {str(partial): sha(partial)}, "ready_for_public": gate,
                         "new_strict_case": CASE, "strict_donor_tokens": costs}
    write_json(FREE, receipt)
    return gate


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("fit", "verify", "free"))
    cli.add_argument("--source", required=True, type=Path)
    cli.add_argument("--gpu", type=int, default=7)
    args = cli.parse_args()
    plan = freeze(args.gpu, args.source)
    with prior.gpu_lease(args.gpu) as device:
        accepted = fit(plan, device)["published"] if args.stage == "fit" else validate(plan, device, args.stage)
    print("second archive graft", args.stage, accepted, flush=True)
    if not accepted:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
