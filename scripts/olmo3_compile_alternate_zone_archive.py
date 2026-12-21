"""Compile a measured alternate-zone branch into the qualified OLMo 3 archive graft."""

import argparse
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import torch

from scripts import audit_olmo3_archive_dev_releases as release
from scripts import olmo3_archive_branch_graft as first
from scripts.ifeval_run import sha, verify, write_json


prior, archive, native, joint = first.prior, first.archive, first.native, first.joint
REPORT = first.REPORT / "alternate_zone_archive_replay"
WORK = first.WORK / REPORT.name
LOCK, REGISTRY, REQUIREMENTS, FIT, RELOAD, FREE = (
    REPORT / f"{name}.json" for name in ("protocol", "registry", "requirements", "fit", "reloaded", "free"))
ROLE = "joint_b1_b4_alternate_zone_archive"
MODEL = archive.REPORT / f"{ROLE}.json"
CASE = "think-author-code-alternate_zone_counts"
CAP = 128


def freeze(gpu):
    if LOCK.exists():
        existing = prior.pinned(LOCK)
        if gpu != existing["gpu"]:
            raise ValueError("Keep the independently frozen native verification device")
        return existing
    original = prior.pinned(first.FREE)
    if not (original["ready_for_public"] and original["short_negative_b1"]["kept_budget"]
            and prior.pinned(first.RELOAD)["reload_pass"]):
        raise ValueError("The incumbent graft has not passed the original archive")
    evidence = prior.pinned(release.OUT)
    paths = sorted((r for r in evidence["paths"] if r["id"] == CASE), key=lambda row: row["shape"])
    if len(paths) != 2 or [row["shape"] for row in paths] != [1, 4] or any(
            not r["strict"] or r["current_graft_natural"]["strict"]
            or len(r["forced_steps"]) != 1 or len(r["tokens"]) > CAP for r in paths):
        raise ValueError("Need an independently repeated one-action strict source in both shapes")
    layout = prior.pinned(release.dev.LOCK)
    dev_cases = {c["id"]: c for c in layout["dev_code"]}
    registry = prior.pinned(archive.LOCK)["cases"] + [dev_cases[key] for key in paths[1]["batch_ids"]]
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
    write_json(REGISTRY, {"pins": {str(file): sha(file) for file in (archive.LOCK, release.dev.LOCK, release.OUT)},
                          "cases": registry})
    inputs = (Path(__file__), Path(first.__file__), Path(native.__file__), Path(joint.__file__), release.OUT,
              release.dev.LOCK, first.MODEL, first.LOCK, first.SCREEN, first.RELOAD, first.FREE, first.FIT,
              first.REQUIREMENTS, REGISTRY, archive.LOCK)
    plan = {"pins": {str(path): sha(path) for path in inputs}, "gpu": gpu, "cap": CAP, "case": CASE,
            "row_radius_tiers": (.01, .02, .03), "max_active_rounds": 8, "max_positions_per_round": 64,
            "rounding_buffer": .0005, "alpha_limit": .05, "dual_iterations": 2400,
            "max_adjacent_moves_per_row": 192,
            "scope": "Retain every incumbent position and floor. Append the measured strict source in B1 and its "
                     "original B4 development cohort. Preserve observed passing siblings in B4, keep the naturally "
                     "incorrect sibling as filler, and use only already editable rows. No new benchmark is read."}
    write_json(LOCK, plan)
    return plan


def layouts():
    previous = prior.freeze()
    controls = first.short_paths(prior.pinned(first.LOCK), previous)
    protected = first.keep_incumbent_successes(previous, controls)
    original = prior.pinned(first.REQUIREMENTS)
    compiled, _, _ = first.layouts(protected, prior.pinned(joint.REQUIREMENTS),
                                   prior.pinned(first.SCREEN)["selected"], controls)
    paths = {r["shape"]: r for r in prior.pinned(release.OUT)["paths"] if r["id"] == CASE}
    cases = {r["id"]: r for r in prior.pinned(REGISTRY)["cases"]}
    lanes = paths[4]["batch_rows"]
    if (paths[4]["batch_ids"] != [row["id"] for row in lanes] or paths[1]["batch_ids"] != [CASE]
            or any(r["input_ids"] != cases[r["id"]]["input_ids"] for r in [*paths.values(), *lanes])):
        raise ValueError("The development layout changed native lane order or prompt IDs")
    new_b4 = []
    for lane in lanes:
        if lane["id"] == CASE:
            new_b4.append({"id": CASE, "input_ids": lane["input_ids"], "kind": "preserve",
                           "target": paths[4]["tokens"]})
        elif lane["strict"]:
            if lane["native_terminal"] not in previous["stops"]:
                raise ValueError("A protected sibling must terminate naturally")
            new_b4.append({"id": lane["id"], "input_ids": lane["input_ids"], "kind": "preserve",
                           "target": lane["tokens"]})
        else:
            new_b4.append({"id": lane["id"], "input_ids": lane["input_ids"], "kind": "filler", "target": []})
    new_b1 = {"id": f"{CASE}::B1", "input_ids": paths[1]["input_ids"], "kind": "preserve",
              "target": paths[1]["tokens"]}
    b4 = [*compiled["calibration"], {"cohort": "original_dev_code_alternate_zone_b4", "rows": new_b4}]
    b1 = [*original["b1_batches"], {"cohort": "original_dev_code_alternate_zone_b1", "rows": [new_b1]}]
    selected = [*original["b1_selected"], {"id": CASE, "tokens": paths[1]["tokens"]}]
    return compiled | {"calibration": b4}, b1, selected, cases


@torch.inference_mode()
def fit(plan, device):
    if FIT.exists():
        return prior.pinned(FIT)
    b4, b1, selected, cases = layouts()
    original = prior.pinned(first.REQUIREMENTS)
    editable = original["editable"]
    ids = torch.tensor(editable, device=device)
    source = prior.READ(first.MODEL)
    net, tokenizer = prior.model({"models": {first.ROLE: source}}, first.ROLE, device)
    for row in [*b4["calibration"][-1]["rows"], *b1[-1]["rows"]]:
        if row["kind"] != "preserve":
            continue
        case = cases[row["id"].removesuffix("::B1")]
        score = prior.OLD.score(case, tokenizer, row["input_ids"], row["target"], set(b4["stops"]))
        if not score["strict"] or first.tokens_of(score) != row["target"]:
            raise ValueError("The measured source did not reproduce isolated strict execution and natural EOS")
    full = b4 | {"calibration": b4["calibration"] + b1}
    steps, frames, conflicts, costs = native.capture(net, full, ids, allow_conflicts=True)
    result = {"pins": {str(LOCK): sha(LOCK)}, "published": False, "capture": costs, "immutable_conflicts": conflicts}
    if conflicts:
        write_json(FIT, result)
        return result
    old = {(row["id"], row["offset"], row["desired"]): row for row in original["positions"]}
    keys = [(frame.key, frame.offset, frame.desired) for frame in frames]
    if not old.keys() <= set(keys) or len(set(keys)) != len(keys):
        raise ValueError("A pre-existing native guard was altered while adding this archive task")
    records = [old.get(key, {"id": f.key, "offset": f.offset, "desired": f.desired, "floor": f.floor})
               for f, key in zip(frames, keys, strict=True)]
    requirement = {"pins": {str(LOCK): sha(LOCK), str(first.REQUIREMENTS): sha(first.REQUIREMENTS)},
                   "positions": records, "b1_batches": b1, "b1_selected": selected, "editable": editable,
                   "preserved_positions": len(old), "additional_positions": len(records) - len(old)}
    write_json(REQUIREMENTS, requirement)
    frames = [replace(frame, floor=row["floor"]) for frame, row in zip(frames, records, strict=True)]
    parity = native.cache_agreement(steps, net.lm_head)
    if parity["mismatching_logits"]:
        raise ValueError("Full-head A/A BF16 readout changed before any edit")
    measured, _ = native.measure(steps)
    for step in steps:
        step.loaded_logits = None
    constraints = native.Constraints(frames, ids)
    head = net.lm_head.weight.index_select(0, ids)
    incumbent = head.double().cpu().numpy()
    guarded = prior.head_rows(b4["models"][prior.CHILD], editable).double().numpy()
    proposal, trace = first.optimize(plan, constraints, measured, net, steps, ids, incumbent, guarded,
                                     b4["settings"]["row_relative_limit"])
    result.update(positions=len(records), parity=parity, trace=trace, editable=editable,
                  preserved_positions=len(old))
    result["pins"][str(REQUIREMENTS)] = sha(REQUIREMENTS)
    if proposal is not None:
        current = b4 | {"edited": editable, "models": b4["models"] | {prior.CHILD: source}}
        with patch.multiple(prior, REPORT=archive.REPORT, WORK=WORK, LOCK=LOCK):
            audit = prior.publish(current, ROLE, proposal, {"compiled_dev_archive_donor": CASE,
                                                            "new_teacher_rollouts": 0})
        result.update(published=True, audit=audit)
        result["pins"][str(MODEL)] = sha(MODEL)
    write_json(FIT, result)
    return result


def validate(stage, device):
    fit_receipt = prior.pinned(FIT)
    if not fit_receipt["published"]:
        return False
    verify(MODEL, fit_receipt["pins"][str(MODEL)])
    b4, _, _, cases = layouts()
    partial = WORK / "free_before_strict_efficiency_gate.json"
    with patch.multiple(joint, FIT=FIT, REQUIREMENTS=REQUIREMENTS, VERIFIED=RELOAD, FREE=partial, ROLE=ROLE), \
            patch.multiple(archive, WORK=WORK, LOCK=REGISTRY):
        if stage == "verify":
            return joint.verify_joint(prior.pinned(joint.LOCK) | {"editable": fit_receipt["editable"]},
                                      b4, device)["reload_pass"]
        if FREE.exists():
            return prior.pinned(FREE)["ready_for_public"]
        receipt = joint.free_joint(b4, device)
    raw = WORK / "joint_free.json"
    verify(raw, receipt["raw_sha256"])
    rows = prior.READ(raw)
    focal = {shape: next(r for r in rows[shape] if r["id"] == CASE) for shape in ("B1", "B4")}
    costs = {shape: len(first.tokens_of(row)) for shape, row in focal.items()}
    net, tokenizer = prior.model({"models": {ROLE: prior.READ(MODEL)}}, ROLE, device)
    negative, = prior.OLD.generate(net, tokenizer, [cases[first.SHORT]], b4 | {"batch": 1})
    budget = prior.pinned(first.FREE)["short_negative_b1"]["limit"]
    negative_tokens = len(first.tokens_of(negative))
    negative_pass = negative["terminal"] in b4["stops"] and negative_tokens <= budget
    accepted = (receipt["ready_for_public"] and negative_pass and max(costs.values()) <= CAP
                and all(row["strict"] and row["terminal"] in b4["stops"] for row in focal.values())
                and all(receipt[s]["exact_registered_paths"] == receipt[s]["registered_paths"] for s in focal))
    result = receipt | {"pins": receipt["pins"] | {str(partial): sha(partial), str(LOCK): sha(LOCK)},
                        "ready_for_public": accepted, "case": CASE, "strict_donor_tokens": costs,
                        "short_negative_b1": {"kept_budget": negative_pass, "strict": negative["strict"],
                                              "tokens": negative_tokens, "limit": budget}}
    write_json(FREE, result)
    return accepted


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("fit", "verify", "free"))
    cli.add_argument("--gpu", type=int, default=4)
    args = cli.parse_args()
    torch.set_float32_matmul_precision("highest")
    plan = freeze(args.gpu)
    with prior.gpu_lease(args.gpu) as device:
        result = fit(plan, device)["published"] if args.stage == "fit" else validate(args.stage, device)
    print("alternate zone archive", args.stage, result, flush=True)
    if not result:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
