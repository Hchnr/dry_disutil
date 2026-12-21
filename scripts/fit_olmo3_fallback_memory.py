"""Write verified fallback decisions into the already compact native BF16 pupil."""

import argparse
from pathlib import Path
from unittest.mock import patch

import torch

from scripts import audit_olmo3_fallback_memory_forks as causal
from scripts import audit_olmo3_fallback_late_teacher as late
from scripts import audit_olmo3_fallback_operational as operation
from scripts import fit_olmo3_state_control as parent
from scripts import olmo3_native_margin_fit as oracle
from scripts.ifeval_run import sha, write_json


study, prior = causal.study, causal.prior
source_origin = study.predecessor
graft = source_origin.previous.graft
ROLE = "fallback_memory_compact"
LOCK, FIT, MODEL = [study.receipt(s) for s in ("physical_protocol", "physical_fit", ROLE)]
MAX_ROWS = 12


def collections(include_old_validation=False):
    parent_reports = source_origin.saved(parent.FREE.parent / "physical_free_raw.json")
    packs = [
        ("new_training", prior.READ(study.SOURCE), study.saved("student"), study.CAP),
        ("state_training", prior.READ(source_origin.CAL), parent_reports["new_source"], source_origin.CAP),
        ("reentry_training", prior.READ(source_origin.previous.CAL), parent_reports["old_training"], 384),
    ]
    if include_old_validation:
        blind = source_origin.saved(study.validation.OUT.parent / "blind_native_causal.json")
        packs.extend((
            ("reentry_prospective", prior.READ(source_origin.previous.HOLD), parent_reports["old_prospective"], 384),
            ("reentry_other_author", prior.READ(source_origin.parent.SUPPLEMENT), parent_reports["old_author"], 384),
            ("state_other_author", prior.READ(study.validation.CASES), blind["author"], source_origin.CAP),
        ))
    return packs


def choose():
    variants = ((causal.OUT, "causal_source"), (late.OUT, "late_teacher_source"),
                (operation.OUT, "operational_source"))
    used_proofs = [path for path, _ in variants if path.exists()]
    options = sorted((item for path, key in variants if path.exists()
                      for item in study.saved(key)["qualified"].values()),
                     key=lambda r: (len(parent.fork(r)), r["teacher"] == "none_operational",
                                    "example" in r["anchor"], r["id"], r["anchor"]))
    edited, selected = set(), {}
    for entry in options:
        if entry["id"] in selected:
            continue
        needed = {t for pair in parent.fork(entry) for t in pair}
        if len(edited | needed) <= MAX_ROWS:
            selected[entry["id"]] = entry
            edited.update(needed)
    return sorted(edited), selected, used_proofs


def calibrate(selected):
    groups = []
    for label, cases, reference, _ in collections():
        for batch in (4, 1):
            shape = str(batch)
            for start in range(0, len(cases), batch):
                lanes = []
                for q, old in zip(cases[start:start + batch], reference[shape][start:start + batch], strict=True):
                    if old["id"] != q["id"]:
                        raise ValueError("Native fit prompt sequence changed")
                    repair = selected.get(q["id"]) if label == "new_training" else None
                    target = repair["states"][shape]["release"]["tokens"] if repair else study.driver.words(old)
                    lanes.append({"id": q["id"], "input_ids": q["input_ids"], "target": target,
                                  "kind": "repair" if repair else "preserve" if old["strict"] else "filler"})
                extent = max((len(r["target"]) for r in lanes if r["kind"] != "filler"), default=0)
                if extent:
                    for row in lanes:
                        if row["kind"] == "filler":
                            row["target"] = row["target"][:extent]
                    groups.append({"cohort": f"{label}_b{shape}", "shape": batch, "rows": lanes})
    return groups


def freeze():
    if LOCK.exists():
        return prior.pinned(LOCK)
    edit, selected, proofs = choose()
    deps = (Path(__file__), Path(oracle.__file__), Path(graft.__file__), study.LOCK, study.receipt("student"),
            parent.FREE, parent.FREE.parent / "physical_free_raw.json", *proofs)
    rule = {"pins": {str(p): sha(p) for p in deps}, "editable": edit,
            "anchors": {key: {"teacher": r["teacher"], "anchor": r["anchor"], "family": r["family"],
                              "actions": parent.fork(r)} for key, r in selected.items()},
            "distinct_initial_actions": len({parent.fork(r)[0] for r in selected.values()}),
            "calibration": calibrate(selected) if selected else [], "row_radius_tiers": [.01, .025, .05],
            "max_active_rounds": 12, "max_positions_per_round": 32, "max_adjacent_moves_per_row": 160,
            "rounding_buffer": .0005, "alpha_limit": .05, "dual_iterations": 2400,
            "scope": "Verified reciprocal native source actions only. Fit the existing output head rows with "
                     "source and older training trajectories that were already strictly valid. Exclude all "
                     "prospective and blind tracks from optimization; reserve them for physical replay "
                     "checks and downstream paired evaluation."}
    write_json(LOCK, rule)
    return rule


@torch.inference_mode()
def fit(gpu):
    if FIT.exists():
        return prior.pinned(FIT)
    plan, base = freeze(), study.freeze()
    pins = {str(LOCK): sha(LOCK)}
    result = {"pins": pins, "published": False, "distinct_initial_actions": plan["distinct_initial_actions"]}
    if not plan["anchors"]:
        write_json(FIT, result | {"failure": "No reciprocal contrast passed native strict source qualification"})
        return prior.pinned(FIT)
    with prior.gpu_lease(gpu) as device:
        torch.set_float32_matmul_precision("highest")
        model, _ = prior.model({"models": {"base": base["model"]}}, "base", device)
        ids = torch.tensor(plan["editable"], device=device)
        original = model.lm_head.weight.index_select(0, ids).double().cpu().numpy()
        steps, frames, clashes, costs = oracle.capture(
            model, base | {"calibration": plan["calibration"], "cap": 384}, ids, allow_conflicts=True)
        result.update(conflicts=clashes, positions=len(frames), capture=costs)
        if clashes:
            write_json(FIT, result | {"failure": "A verified trained program revealed an immutable vocabulary rival"})
            return prior.pinned(FIT)
        agreement = oracle.cache_agreement(steps, model.lm_head)
        if agreement["mismatching_logits"]:
            raise ValueError("Native and cached full-vocabulary logits are not identical")
        values, _ = oracle.measure(steps)
        for step in steps:
            step.loaded_logits = None
        conditions = oracle.Constraints(frames, ids)
        output, trace = graft.optimize(plan, conditions, values, model, steps, ids, original, original, .0501)
        result.update(trace=trace, cache_parity=agreement)
        if output is None:
            write_json(FIT, result | {"failure": "No compared bounded native candidate preserved all training tracks"})
            return prior.pinned(FIT)
        with patch.multiple(prior, REPORT=study.REPORT, WORK=study.WORK, LOCK=LOCK):
            audit = prior.publish({"models": {prior.CHILD: base["model"]}, "edited": plan["editable"]}, ROLE, output,
                                  {"distinct_initial_actions": plan["distinct_initial_actions"], "train_only": True})
        result.update(published=True, audit=audit)
        pins[str(MODEL)] = sha(MODEL)
    write_json(FIT, result)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpu", type=int, default=3)
    args = p.parse_args()
    print(fit(args.gpu), flush=True)
