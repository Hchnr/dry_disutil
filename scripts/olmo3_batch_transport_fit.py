"""Compile archive-only successful paths for the two physical decoding geometries."""

import argparse
from collections import Counter
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import torch
from transformers import GenerationConfig, LogitsProcessorList

from scripts import olmo3_batch_transport_archive as archive
from scripts import olmo3_native_margin_fit as native
from scripts import olmo3_trajectory_consolidation as prior
from scripts.ifeval_run import sha, verify, write_json


LOCK = archive.REPORT / "joint_protocol.json"
FIT = archive.REPORT / "joint_fit.json"
REQUIREMENTS = archive.REPORT / "joint_requirements.json"
VERIFIED = archive.REPORT / "joint_reloaded.json"
FREE = archive.REPORT / "joint_free.json"
ROLE = "joint_b1_b4"


def freeze(gpu):
    previous = prior.freeze()
    if LOCK.exists():
        data = prior.pinned(LOCK)
        if data["gpu"] != gpu:
            raise ValueError("Joint native fit and reload must run on the same GPU")
        return data, previous
    source = native.REPORT / f"{native.ROLE}.json"
    older = prior.REPORT / f"{prior.FITTED}.json"
    p, q = (prior.head_rows(prior.READ(path), previous["edited"]).double() for path in (source, older))
    delta = p - q
    sources = (Path(__file__), Path(archive.__file__), Path(native.__file__), archive.LOCK,
               source, older, native.REQUIREMENTS, native.VERIFIED, native.REPORT / "archived_free_b4.json")
    data = {"pins": {str(path): sha(path) for path in sources}, "gpu": gpu,
            "editable": previous["edited"], "max_release_trials": 4, "max_forced_release_tokens": 1,
            "max_rounds": 16, "max_active_per_round": 48, "rounding_slack": .0625,
            "row_limit_from_guarded": previous["settings"]["row_relative_limit"],
            "max_added_relative_row": .02,
            "prior_b4_repair_l2": float(delta.norm()),
            "prior_b4_repair_row_relative": float((delta.norm(dim=1) / q.norm(dim=1)).max()),
            "eligibility": "Keep B4 original floors. In B1 keep naturally strict incumbent paths. A strict donor or "
                           "B4 alternative is eligible only if no fixed pair blocks its complete same-shape token path. "
                           "For a blocked path allow one editable first-action fork, then free generation, in frozen order, "
                           "at most four archive cases. Accept only a strict released path with no immutable conflicts. "
                           "No old or new public holdout is used in construction or selection.",
            "dose": "Report whether the achieved added displacement lies within the previous B4 correction's L2 and "
                    "relative row limits; this is diagnostic. An added row move above 2% or original guarded move above "
                    "the existing 20% trust region is rejected. Do not claim matched dose if above the previous correction.",
            "gate": "Sealed candidate must pass both layout full-vocabulary reloaded margins and keep all eligible "
                    "strict B1 paths and 17 original B4 successes in free native generation on the fit GPU."}
    write_json(LOCK, data)
    return data, previous


def make_trial(target, case, incumbent, previous):
    current = incumbent["tokens"]
    desired = target["tokens"]
    pivot = prior.OLD.oracle.common_prefix(current, desired)
    if pivot >= min(len(current), len(desired) - 1):
        return None
    if not set((current[pivot], desired[pivot])) & set(previous["edited"]):
        return None
    patcher = prior.OLD.oracle.BranchPatch(case["input_ids"], current, desired[:pivot + 1], pivot, 1)
    return patcher, pivot


@torch.inference_mode()
def release(net, tok, case, patcher, previous):
    inputs = torch.tensor([case["input_ids"]], device=net.device)
    settings = GenerationConfig(max_new_tokens=previous["cap"], do_sample=False,
                                pad_token_id=net.config.pad_token_id, eos_token_id=sorted(previous["stops"]), use_cache=True)
    with prior.OLD.olmo_layer_rope(net):
        row = net.generate(input_ids=inputs, attention_mask=torch.ones_like(inputs), generation_config=settings,
                           logits_processor=LogitsProcessorList([patcher]))[0].tolist()
    if row[:inputs.shape[1]] != case["input_ids"] or len(patcher.steps) != 1:
        raise ValueError("The archived editable-action branch did not reach the registered prefix")
    return prior.OLD.score(case, tok, case["input_ids"], row[inputs.shape[1]:], set(previous["stops"]))


def capture_path(net, previous, ids, entry):
    row = {"id": entry["key"], "input_ids": entry["input_ids"],
           "kind": "preserve" if entry["source"] == "guard_b1" else "restore_correct", "target": entry["tokens"]}
    batch = {"cohort": "joint_B1", "rows": [row]}
    steps, frames, conflicts, use = native.capture(net, previous | {"calibration": [batch]}, ids, allow_conflicts=True)
    mismatch = sum(f.native_top != f.desired for f in frames)
    if entry["source"] == "guard_b1" and (conflicts or mismatch):
        raise ValueError("A true native single-row completion did not reproduce its own sequence")
    return batch, steps, frames, conflicts, use


def collect_paths(plan, previous, net, tok, ids, b1):
    record = archive.freeze(plan["gpu"])[0]
    candidates = sorted(b1["candidates"], key=lambda q: (q["source"] != "guard_b1", q["source"] != "parent_b1", q["id"]))
    cases = {q["id"]: q for q in record["cases"]}
    incumbent_file = archive.WORK / f"b1_{archive.CURRENT}.json"
    verify(incumbent_file, prior.pinned(archive.REPORT / incumbent_file.name)["raw_sha256"])
    incumbent = {row["id"]: row for row in prior.READ(incumbent_file)["rows"]}
    batches, steps, frames, diagnostics, costs, selected = [], [], [], [], [], []
    used_releases = 0
    for entry in candidates:
        batch, new_steps, new_frames, conflicts, use = capture_path(net, previous, ids, entry)
        costs.extend(use)
        record = {"id": entry["id"], "source": entry["source"], "fixed_path_conflicts": len(conflicts),
                  "first_immutable_conflict": conflicts[0] if conflicts else None}
        if conflicts and used_releases < plan["max_release_trials"]:
            case = cases[entry["id"]]
            trial = make_trial(entry, case, incumbent[entry["id"]], previous)
            if trial is not None:
                used_releases += 1
                patcher, pivot = trial
                generated = release(net, tok, case, patcher, previous)
                record["one_action_release"] = {"offset": pivot, "action": patcher.steps[0], "strict": generated["strict"],
                                                "correct": generated["correct"], "finish": generated["finish"],
                                                "prompt_tokens": len(case["input_ids"]), "generated_tokens": len(generated["tokens"]) + int(generated["terminal"] is not None)}
                if generated["strict"]:
                    entry = entry | {"tokens": generated["tokens"] + [generated["terminal"]], "source": "released_b1"}
                    batch, new_steps, new_frames, conflicts, second_use = capture_path(net, previous, ids, entry)
                    costs.extend(second_use)
                    record["released_path_conflicts"] = len(conflicts)
        record["selected"] = not conflicts
        diagnostics.append(record)
        print("B1 transport screen", record, flush=True)
        if conflicts:
            continue
        batches.append(batch)
        steps.extend(new_steps)
        frames.extend(new_frames)
        selected.append(entry)
    return batches, steps, frames, selected, diagnostics, costs


def refine(plan, previous, device):
    if FIT.exists():
        return prior.pinned(FIT)
    b1 = prior.pinned(archive.RESULT)
    if b1["gpu"] != plan["gpu"]:
        raise ValueError("B1 path archive came from the wrong GPU")
    models = archive.existing_models(previous)
    net, tok = prior.model(previous | {"models": models}, archive.CURRENT, device)
    ids = torch.tensor(plan["editable"], device=device)
    batches, b1_steps, b1_frames, paths, rejected, costs = collect_paths(plan, previous, net, tok, ids, b1)
    result = {"pins": {str(path): sha(path) for path in (LOCK, archive.RESULT)}, "published": False,
              "b1_screen": rejected, "b1_capture": costs, "selected_b1_paths": dict(Counter(r["source"] for r in paths))}
    if not any(r["source"] != "guard_b1" for r in paths):
        result["fit_failure"] = "No extra strict B1 path survived the immutable-prefix or native single-action release screen"
        write_json(FIT, result)
        return result

    b4_steps, b4_frames, conflicts, b4_costs = native.capture(net, previous, ids)
    original = prior.pinned(native.REQUIREMENTS)["positions"]
    expected = [(q["id"], q["offset"], q["desired"]) for q in original]
    if conflicts or expected != [(f.key, f.offset, f.desired) for f in b4_frames]:
        raise ValueError("The B4 constraints changed while collecting B1 paths")
    b4_frames = [replace(f, floor=q["floor"]) for f, q in zip(b4_frames, original, strict=True)]
    full = previous | {"calibration": previous["calibration"] + batches}
    frames, steps = b4_frames + b1_frames, b4_steps + b1_steps
    new_guards = [{"id": f.key, "offset": f.offset, "desired": f.desired, "floor": f.floor, "kind": f.kind} for f in b1_frames]
    write_json(REQUIREMENTS, {"pins": {str(path): sha(path) for path in (LOCK, archive.RESULT, native.REQUIREMENTS)},
                              "b1_selected": paths, "b1_batches": batches, "positions": original + new_guards})
    result["pins"][str(REQUIREMENTS)] = sha(REQUIREMENTS)
    # Legacy proposal code is retained; permit its cached head oracle only after exact bit A/A on both layouts.
    with torch.inference_mode():
        different = torch.stack([(net.lm_head(s.hidden).view(torch.int16) != s.loaded_logits.view(torch.int16)).count_nonzero()
                                 for s in steps]).cpu()
    result["bit_a_a"] = {"B4_calls": len(b4_steps), "B1_calls": len(b1_steps), "different_words": int(different.sum())}
    if int(different.sum()):
        result["fit_failure"] = "Isolated head reuse did not pass the prespecified exact BF16 two-layout check"
        write_json(FIT, result)
        return result
    proxy = net.lm_head.weight.detach().index_select(0, ids)
    guarded = prior.head_rows(previous["models"][prior.CHILD], plan["editable"]).to(device)
    value, history, parity, fallback, reason = native.refine(net, steps, frames, ids, proxy, guarded, plan, full)
    result.update(b4_capture=b4_costs, radii_trace=history, head_a_a=parity, fallback_forward_calls=fallback,
                  constraining_positions=len(frames), b1_positions=len(b1_frames), b4_positions=len(b4_frames))
    if reason is None:
        start = proxy.cpu().double()
        diff = value.double() - start
        row_max = float((diff.norm(dim=1) / start.norm(dim=1)).max())
        l2 = float(diff.norm())
        result["added_displacement"] = {"l2": l2, "max_row_relative": row_max, "at_most_prior_b4_repair_dose":
                                        l2 <= plan["prior_b4_repair_l2"] and row_max <= plan["prior_b4_repair_row_relative"]}
        if row_max > plan["max_added_relative_row"]:
            reason = "Feasible joint constraints only at an out-of-budget added displacement"
    if reason is not None:
        result["fit_failure"] = reason
    else:
        with patch.multiple(prior, REPORT=archive.REPORT, WORK=archive.WORK, LOCK=LOCK):
            audit = prior.publish(previous, ROLE, value, {"base": archive.CURRENT, "archived_joint_inputs": str(REQUIREMENTS),
                                                          "fresh_results_used": False})
        result.update(published=True, physical_audit=audit,
                      altered_coordinates_from_incumbent=int((value != proxy.cpu()).sum()))
        result["pins"][str(archive.REPORT / f"{ROLE}.json")] = sha(archive.REPORT / f"{ROLE}.json")
    write_json(FIT, result)
    return result


def candidate_net(previous, device):
    spec = prior.READ(archive.REPORT / f"{ROLE}.json")
    return prior.model(previous | {"models": {ROLE: spec}}, ROLE, device)


def verify_joint(plan, previous, device):
    if VERIFIED.exists():
        return prior.pinned(VERIFIED)
    fitted = prior.pinned(FIT)
    if not fitted["published"]:
        raise ValueError("There is no physical joint candidate")
    requirements = prior.pinned(REQUIREMENTS)
    net, _ = candidate_net(previous, device)
    ids = torch.tensor(plan["editable"], device=device)
    complete = previous | {"calibration": previous["calibration"] + requirements["b1_batches"]}
    steps, frames, conflicts, costs = native.capture(net, complete, ids, allow_conflicts=True)
    expected = requirements["positions"]
    measured, _ = native.measure(steps)
    observed = [(f.key, f.offset, f.desired) for f in frames]
    identities = observed == [(row["id"], row["offset"], row["desired"]) for row in expected]
    failures = []
    if identities and not conflicts:
        failures = [q | {"native_winner": int(row[3]), "native_margin": float(row[0] - row[1])}
                    for q, row in zip(expected, measured, strict=True)
                    if q["desired"] != int(row[3]) or row[0] - row[1] < q["floor"] - 1e-6]
    report = {"pins": {str(path): sha(path) for path in (FIT, REQUIREMENTS)}, "gpu": device.index,
              "archived_identity": identities, "reload_pass": identities and not conflicts and not failures,
              "failures": failures, "immutable_conflicts": conflicts, "capture": costs, "positions": len(measured)}
    write_json(VERIFIED, report)
    return report


def free_joint(previous, device):
    if FREE.exists():
        return prior.pinned(FREE)
    if not prior.pinned(VERIFIED)["reload_pass"]:
        raise ValueError("Free generation gate requires both native geometries to pass on reloaded weights")
    data = prior.pinned(REQUIREMENTS)
    all_cases = prior.pinned(archive.LOCK)["cases"]
    source = prior.cross.freeze()
    lookup = {row["id"]: row for cohort in prior.COHORTS for row in
              (source["old_repairs"] if cohort == "old_repairs" else source["sets"][cohort])}
    lookup.update({q["id"]: q for q in all_cases})
    b4_records = [r for batch in previous["calibration"] for r in batch["rows"]]
    b1_expected = {r["id"]: r["tokens"] for r in data["b1_selected"]}
    b4_expected = {r["id"]: r["target"] for r in b4_records if r["kind"] != "filler"}
    required4 = {r["id"] for r in b4_records if r["kind"] == "preserve"}
    net, tokenizer = candidate_net(previous, device)
    b4 = prior.OLD.generate(net, tokenizer, [lookup[r["id"]] for r in b4_records], previous)
    b1 = prior.OLD.generate(net, tokenizer, [lookup[q["id"]] for q in data["b1_selected"]], previous | {"batch": 1})

    def summarize(rows, expected, required):
        found = {q["id"] for q in rows if q["strict"]}
        exact = [q["id"] for q in rows if q["id"] in expected and q["terminal"] is not None
                 and q["tokens"] + [q["terminal"]] == expected[q["id"]]]
        return {"strict": len(found), "required_strict": len(required), "missed_required": sorted(required - found),
                "exact_registered_paths": len(exact), "registered_paths": len(expected)}

    s4, s1 = summarize(b4, b4_expected, required4), summarize(b1, b1_expected, set(b1_expected))
    raw = archive.WORK / "joint_free.json"
    write_json(raw, {"gpu": device.index, "B1": b1, "B4": b4})
    report = {"pins": {str(path): sha(path) for path in (VERIFIED, REQUIREMENTS)}, "gpu": device.index,
              "B1": s1, "B4": s4, "ready_for_public": not (s4["missed_required"] or s1["missed_required"]),
              "raw_sha256": sha(raw)}
    write_json(FREE, report)
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=("freeze", "fit", "verify", "free"))
    ap.add_argument("--gpu", type=int, default=0)
    options = ap.parse_args()
    frozen, previous = freeze(options.gpu)
    if options.stage == "freeze":
        return
    with prior.gpu_lease(options.gpu) as device:
        if options.stage == "fit":
            result = refine(frozen, previous, device)
            print("joint fit", result["published"], result.get("fit_failure"), flush=True)
            if not result["published"]:
                raise SystemExit(2)
        elif options.stage == "verify":
            result = verify_joint(frozen, previous, device)
            print("joint verified", result["reload_pass"], flush=True)
            if not result["reload_pass"]:
                raise SystemExit(2)
        else:
            result = free_joint(previous, device)
            print("joint free", result["B1"], result["B4"], result["ready_for_public"], flush=True)


if __name__ == "__main__":
    main()
