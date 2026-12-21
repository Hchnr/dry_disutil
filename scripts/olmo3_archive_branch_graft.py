"""Fit a causally executable archive branch while carrying forward native guards."""

import argparse
from collections import Counter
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
from scripts import olmo3_parent_projection as parent
from scripts import olmo3_trajectory_consolidation as prior
from scripts.ifeval_run import sha, verify, write_json


REPORT = archive.REPORT / "causal_archive_graft"
WORK = archive.WORK / REPORT.name
LOCK, SCREEN, REQUIREMENTS, FIT, RELOAD, FREE = (REPORT / name for name in (
    "protocol.json", "screen.json", "requirements.json", "fit.json", "reloaded.json", "free.json"))
ROLE = "joint_b1_b4_causal_archive_graft"
MODEL = archive.REPORT / f"{ROLE}.json"
POSITIVE = "cross-prompt-holdout-modular_slice_match_count"
SHORT = "cross-prompt-support-cross_inventory_class_matches"
BUDGETS = (.01, .03, .07)


def freeze(gpu, evidence):
    if LOCK.exists():
        plan = prior.pinned(LOCK)
        if gpu != plan["gpu"] or str(evidence) != plan["source_evidence"]:
            raise ValueError("The archive input and verification device have already been fixed")
        return plan
    proof = prior.pinned(parent.FREE)
    if not proof["ready_for_public"] or not prior.pinned(parent.RELOAD)["reload_pass"]:
        raise ValueError("The current projection did not pass its independently reloaded archive gates")
    prior.pinned(evidence)
    verify(parent.MODEL, prior.pinned(parent.FIT)["pins"][str(parent.MODEL)])
    sources = (Path(__file__), Path(native.__file__), Path(discrete.__file__), Path(rounded.__file__),
               Path(prior.__file__), Path(joint.__file__), joint.LOCK, joint.REQUIREMENTS, prior.LOCK, archive.LOCK,
               parent.FIT, parent.RELOAD, parent.FREE, parent.MODEL, parent.WORK / "joint_free.json", evidence)
    verify(parent.WORK / "joint_free.json", proof["raw_sha256"])
    plan = {"pins": {str(path): sha(path) for path in sources}, "source_evidence": str(evidence), "gpu": gpu,
            "required_positive_case": POSITIVE, "max_extra_rows": 4, "max_active_rounds": 8,
            "max_positions_per_round": 64, "rounding_buffer": .0005, "alpha_limit": .05,
            "dual_iterations": 2400, "max_adjacent_moves_per_row": 192, "row_radius_tiers": BUDGETS,
            "scope": "Use verified strict source paths only for the registered archive problem. Protect the separate "
                     "short incorrect natural path without counting it as correct. Replace the positive's old "
                     "incorrect B4 path. All other original paths and floors remain. First test writebacks on the "
                     "original rows; add up to four output rows only if immutable archive conflicts require this. "
                     "Do not read exposed public tests or new evaluation outcomes in screening or fitting."}
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
    write_json(LOCK, plan)
    return plan


def tokens_of(row):
    return row["tokens"] + ([] if row["terminal"] is None else [row["terminal"]])


def archive_choices(plan, previous, tokenizer):
    evidence = prior.pinned(Path(plan["source_evidence"]))
    case = next(r for r in prior.pinned(archive.LOCK)["cases"] if r["id"] == POSITIVE)
    batch = next(b for b in previous["calibration"] if POSITIVE in {r["id"] for r in b["rows"]})
    old = next(row for row in batch["rows"] if row["id"] == POSITIVE)
    if old["kind"] != "restore_shorter" or prior.OLD.score(case, tokenizer, case["input_ids"], old["target"],
                                                              set(previous["stops"]))["strict"]:
        raise ValueError("The B4 path subject to replacement must be the earlier confirmed incorrect path")
    verified = []
    for path in evidence["paths"]:
        if path["id"] != POSITIVE or not path["strict"]:
            continue
        shape = path["shape"]
        wanted = [POSITIVE] if shape == 1 else [r["id"] for r in batch["rows"]]
        if (shape not in (1, len(batch["rows"])) or path["batch_ids"] != wanted or
                path["input_ids"] != case["input_ids"] or len(path["forced_steps"]) > 1):
            raise ValueError("Source branch changed the registered archive geometry, prompt, or intervention dose")
        result = prior.OLD.score(case, tokenizer, case["input_ids"], path["tokens"], set(previous["stops"]))
        if not result["strict"] or len(path["tokens"]) > previous["cap"] or tokens_of(result) != path["tokens"]:
            raise ValueError("Source branch failed to reproduce its independently executable native EOS")
        verified.append(path)
    return sorted(verified, key=lambda r: (-r["shape"], not r["native"], len(r["tokens"])))


def layouts(previous, original, chosen, negatives):
    adopted = {path["shape"]: path for path in chosen}
    b4 = [{**batch, "rows": [row | {"target": adopted[4]["tokens"], "kind": "preserve"}
                            if 4 in adopted and row["id"] == POSITIVE else row for row in batch["rows"]]}
          for batch in previous["calibration"]]
    b1_batches, b1_selected = list(original["b1_batches"]), list(original["b1_selected"])
    if 1 in adopted:
        if any(row["id"] == POSITIVE for row in b1_selected):
            raise ValueError("The candidate would overwrite a previously protected strict B1 path")
        path = adopted[1]
        row = {"id": f"{POSITIVE}::B1", "input_ids": path["input_ids"], "kind": "preserve", "target": path["tokens"]}
        b1_batches.append({"cohort": "joint_B1_causal_support", "rows": [row]})
        b1_selected.append({"id": POSITIVE, "tokens": path["tokens"]})
    if 1 in negatives:
        path = negatives[1]
        b1_batches.append({"cohort": "joint_B1_short_negative", "rows": [
            {"id": f"{SHORT}::B1", "input_ids": path["input_ids"], "kind": "restore_shorter", "target": path["tokens"]}]})
    return previous | {"calibration": b4}, b1_batches, b1_selected


def choose_extras(conflicts, edited, stops, maximum):
    choices = Counter()
    for event in conflicts:
        token = event["desired"]
        if token in stops:
            token = event["best_immutable"]
        if token not in stops and token not in edited:
            choices[token] += 1
    return [token for token, _ in sorted(choices.items(), key=lambda pair: (-pair[1], pair[0]))[:maximum]]


def short_paths(plan, previous):
    paths = prior.pinned(Path(plan["source_evidence"])).get("negative_paths", [])
    batch = next(b for b in previous["calibration"] if SHORT in {r["id"] for r in b["rows"]})
    archived = next(row for row in batch["rows"] if row["id"] == SHORT)
    selected = {}
    for path in paths:
        if path["id"] != SHORT:
            continue
        wanted = [SHORT] if path["shape"] == 1 else [r["id"] for r in batch["rows"]]
        if (path["shape"] not in (1, 4) or path["shape"] in selected or path["batch_ids"] != wanted or
                path["input_ids"] != archived["input_ids"] or path["strict"] or not path["native"] or
                path["forced_steps"] or not path["tokens"] or path["tokens"][-1] not in previous["stops"]):
            raise ValueError("The short-cost path must be the same unforced incorrect archive case with EOS")
        selected[path["shape"]] = path
    if set(selected) != {1, 4}:
        raise ValueError("Both natural short negative geometries must be present before fitting")
    return selected


def keep_incumbent_successes(previous, negatives):
    raw = prior.READ(parent.WORK / "joint_free.json")
    passed = {r["id"]: tokens_of(r) for r in raw["B4"] if r["strict"]}
    batches = [{**batch, "rows": [row | {"target": passed[row["id"]], "kind": "preserve"}
                                if row["kind"] == "filler" and row["id"] in passed else row for row in batch["rows"]]}
               for batch in previous["calibration"]]
    for batch in batches:
        for i, row in enumerate(batch["rows"]):
            if row["id"] == SHORT:
                if row["kind"] != "filler":
                    raise ValueError("The short negative must not overwrite a previous obligation")
                batch["rows"][i] = row | {"target": negatives[4]["tokens"], "kind": "restore_shorter"}
    return previous | {"calibration": batches}


@torch.inference_mode()
def screen(plan, previous, original, negatives, net, tokenizer, device):
    if SCREEN.exists():
        return prior.pinned(SCREEN)
    original_ids = list(previous["edited"])
    edited = list(original_ids)
    chosen, observations = [], []
    for path in archive_choices(plan, previous, tokenizer):
        if any(r["shape"] == path["shape"] for r in chosen):
            continue
        kept_ids = edited.copy()
        compiled, b1, _ = layouts(previous, original, [*chosen, path], negatives)
        batch = next(batch for batch in (compiled["calibration"] if path["shape"] == 4 else b1)
                     if any(r["id"] in (POSITIVE, f"{POSITIVE}::B1") for r in batch["rows"]))
        for _ in range(plan["max_extra_rows"] + 1):
            ids = torch.tensor(edited, device=device)
            _, _, conflicts, cost = native.capture(net, compiled | {"calibration": [batch]}, ids, allow_conflicts=True)
            new = [q for q in conflicts if q["id"] in (POSITIVE, f"{POSITIVE}::B1")]
            observations.append({"shape": path["shape"], "available_edit_ids": edited.copy(), "conflicts": conflicts,
                                 "capture": cost, "source_branch": path.get("source", "registered")})
            if not conflicts:
                chosen.append(path)
                break
            if len(new) != len(conflicts):
                raise ValueError("Preserved sibling had an immutable conflict on the previously qualified model")
            add = choose_extras(new, edited, previous["stops"], 1)
            if not add or len(edited) >= len(original_ids) + plan["max_extra_rows"]:
                edited = kept_ids
                break
            edited = sorted(set(edited) | set(add))
    result = {"pins": {str(LOCK): sha(LOCK)}, "selected": chosen, "editable": edited, "observations": observations}
    write_json(SCREEN, result)
    return result


def revised_archive(lock, previous, old, steps, frames, selected, b1_batches, b1_selected, edited):
    original = {(r["id"], r["offset"], r["desired"]): r for r in old["positions"]}
    replaced = {POSITIVE} if any(r["shape"] == 4 for r in selected) else set()
    original = {key: value for key, value in original.items() if key[0] not in replaced}
    actual = {(f.key, f.offset, f.desired) for f in frames}
    if not original.keys() <= actual or not steps or len(actual) != len(frames):
        raise ValueError("New branch changed an unrelated original token obligation")
    revised = [original.get((f.key, f.offset, f.desired),
                            {"id": f.key, "offset": f.offset, "desired": f.desired, "floor": f.floor}) for f in frames]
    document = {"pins": {str(lock): sha(lock), str(SCREEN): sha(SCREEN), str(joint.REQUIREMENTS): sha(joint.REQUIREMENTS)},
                "b1_batches": b1_batches, "b1_selected": b1_selected, "positions": revised, "editable": edited,
                "replaced_original_positions": sum(r["id"] in replaced for r in old["positions"]),
                "preserved_original_positions": len(original), "new_positions": len(revised) - len(original)}
    write_json(REQUIREMENTS, document)
    return [replace(f, floor=row["floor"]) for f, row in zip(frames, revised, strict=True)]


def optimize(plan, constraints, initial, net, steps, ids, incumbent, guarded, guarded_limit):
    states = constraints.states
    predicted_scores = states @ incumbent.T
    row_norm = np.linalg.norm(incumbent, axis=1)
    guarded_norm = np.linalg.norm(guarded, axis=1)
    grid = rounded.bf16_grid()
    trace = []
    for tier in plan["row_radius_tiers"]:
        active, measured = {}, initial
        radii = tier * row_norm
        proposed = torch.from_numpy(incumbent.astype(np.float32)).bfloat16()
        for iteration in range(plan["max_active_rounds"] + 1):
            margins, mask = constraints.violations(measured)
            bad = sorted(np.flatnonzero(mask), key=lambda i: (margins[i] - constraints.floors[i], i))
            absolute = proposed.double().numpy()
            relative = float(np.max(np.linalg.norm(absolute - incumbent, axis=1) / row_norm))
            guarded_move = float(np.max(np.linalg.norm(absolute - guarded, axis=1) / guarded_norm))
            detail = {"tier": tier, "iteration": iteration, "unmet": len(bad), "active_bounds": len(active),
                      "native_row_max_relative": relative, "guarded_max_relative": guarded_move,
                      "examples": [constraints.detail(i, measured, margins) for i in bad[:4]]}
            trace.append(detail)
            print("archive graft", detail, flush=True)
            if not bad and relative <= tier * 1.002 and guarded_move <= guarded_limit:
                return proposed, trace
            if not bad or iteration == plan["max_active_rounds"]:
                break
            for number in bad[:plan["max_positions_per_round"]]:
                rounded.add_active(grid, predicted_scores, measured, plan, constraints, radii, number, active)
            correction, detail["solve"] = rounded.solve_ball(states, active, radii, plan)
            if detail["solve"]["max_primal_residual"] > .005:
                break
            proposed, detail["snap"] = discrete.repair_snap(grid, incumbent, incumbent + correction,
                                                           states, active, radii, plan["max_adjacent_moves_per_row"])
            net.lm_head.weight.index_copy_(0, ids, proposed.to(ids.device))
            measured, _ = native.measure(steps, net.lm_head)
    return None, trace


@torch.inference_mode()
def fit(plan, device, screen_only=False):
    if FIT.exists() and not screen_only:
        return prior.pinned(FIT)
    raw = prior.freeze()
    negatives = short_paths(plan, raw)
    previous = keep_incumbent_successes(raw, negatives)
    original = prior.pinned(joint.REQUIREMENTS)
    net, tokenizer = prior.model({"models": {parent.ROLE: prior.READ(parent.MODEL)}}, parent.ROLE, device)
    selected = screen(plan, previous, original, negatives, net, tokenizer, device)
    if screen_only:
        return selected
    result = {"pins": {str(LOCK): sha(LOCK), str(SCREEN): sha(SCREEN)}, "published": False}
    if not any(row["shape"] == 4 for row in selected["selected"]):
        result["failure"] = "No strict B4 source branch could be expressed with the frozen editable-row allowance"
        write_json(FIT, result)
        return result
    compiled, b1_batches, b1_selected = layouts(previous, original, selected["selected"], negatives)
    edited = selected["editable"]
    ids = torch.tensor(edited, device=device)
    full = compiled | {"calibration": compiled["calibration"] + b1_batches}
    steps, frames, conflicts, cost = native.capture(net, full, ids, allow_conflicts=True)
    if conflicts:
        raise ValueError(f"Rebuilding all paths changed a noneditable archive margin: {conflicts[:4]}")
    frames = revised_archive(LOCK, compiled, original, steps, frames, selected["selected"], b1_batches, b1_selected, edited)
    parity = native.cache_agreement(steps, net.lm_head)
    if parity["mismatching_logits"]:
        raise ValueError("Cached BF16 readout is not the actual native full head")
    measured, _ = native.measure(steps)
    for step in steps:
        step.loaded_logits = None
    constraints = native.Constraints(frames, ids)
    incumbent = net.lm_head.weight.index_select(0, ids).double().cpu().numpy()
    guarded = prior.head_rows(previous["models"][prior.CHILD], edited).double().numpy()
    rows, trace = optimize(plan, constraints, measured, net, steps, ids, incumbent, guarded,
                           previous["settings"]["row_relative_limit"])
    result.update(positions=len(frames), editable=edited, capture=cost, parity=parity, trace=trace,
                  source_shapes=[p["shape"] for p in selected["selected"]])
    result["pins"][str(REQUIREMENTS)] = sha(REQUIREMENTS)
    if rows is not None:
        with patch.multiple(prior, REPORT=archive.REPORT, WORK=WORK, LOCK=LOCK):
            audit = prior.publish(previous | {"edited": edited}, ROLE, rows, {"archive_causal_graft": True,
                                  "positions": len(frames), "new_teacher_rollouts": 0})
        result.update(published=True, audit=audit,
                      edited_from_current=int(np.count_nonzero(rows.double().numpy() - incumbent)))
        result["pins"][str(MODEL)] = sha(MODEL)
    else:
        result["failure"] = "No native full-vocabulary solution met the frozen radius and protected margin requirements"
    write_json(FIT, result)
    return result


def validate(plan, stage, device):
    proposal = prior.pinned(FIT)
    if not proposal["published"]:
        raise ValueError("No archive-graft model was issued")
    verify(MODEL, proposal["pins"][str(MODEL)])
    old = prior.pinned(joint.REQUIREMENTS)
    chosen = prior.pinned(SCREEN)
    raw = prior.freeze()
    negatives = short_paths(plan, raw)
    original = keep_incumbent_successes(raw, negatives)
    compiled, _, _ = layouts(original, old, chosen["selected"], negatives)
    editable = proposal["editable"]
    with patch.multiple(joint, FIT=FIT, REQUIREMENTS=REQUIREMENTS, VERIFIED=RELOAD, FREE=FREE, ROLE=ROLE), \
            patch.object(archive, "WORK", WORK):
        if stage == "verify":
            return joint.verify_joint(prior.pinned(joint.LOCK) | {"editable": editable}, compiled, device)["reload_pass"]
        receipt = joint.free_joint(compiled, device)
    if "short_negative_b1" not in receipt:
        case = next(row for row in prior.pinned(archive.LOCK)["cases"] if row["id"] == SHORT)
        net, tokenizer = prior.model({"models": {ROLE: prior.READ(MODEL)}}, ROLE, device)
        output, = prior.OLD.generate(net, tokenizer, [case], original | {"batch": 1})
        total = len(tokens_of(output))
        limit = len(negatives[1]["tokens"])
        kept = output["terminal"] in original["stops"] and total <= limit
        receipt["short_negative_b1"] = {"case": SHORT, "native_eos": output["terminal"], "tokens": total,
                                         "kept_budget": kept, "limit": limit, "strict": output["strict"]}
        receipt["ready_for_public"] = receipt["ready_for_public"] and kept and all(
            receipt[b]["exact_registered_paths"] == receipt[b]["registered_paths"] for b in ("B1", "B4"))
        write_json(FREE, receipt)
    return receipt["ready_for_public"]


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("screen", "fit", "verify", "free"))
    cli.add_argument("--evidence", type=Path, required=True)
    cli.add_argument("--gpu", type=int, default=0)
    args = cli.parse_args()
    plan = freeze(args.gpu, args.evidence)
    with prior.gpu_lease(args.gpu) as device:
        if args.stage in ("screen", "fit"):
            screened = args.stage == "screen"
            receipt = fit(plan, device, screen_only=screened)
            accepted = bool(receipt["selected"]) if screened else receipt["published"]
        else:
            accepted = validate(plan, args.stage, device)
    print("archive causal graft", args.stage, accepted, flush=True)
    if not accepted:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
