"""Repair only near-rounding protected outputs after the frozen IF minimum-norm solve."""

import argparse
import gc
from pathlib import Path
from unittest.mock import patch

import torch
from tokenizers import Tokenizer

from scripts import olmo31_if_entry_minimum_motion as source

prior, trial, io = source.prior, source.trial, source.io
REPORT = source.REPORT.parent / "if_entry_bf16_guard_repair"
WORK = source.WORK.parent / "olmo31_if_entry_bf16_guard_repair"
LOCK = REPORT / "protocol.json"
TOLERANCE = 0.0625
DOSE_TOL = 0.001
CAP = 12


def freeze():
    author = source.freeze()
    if LOCK.exists():
        plan = trial.read(LOCK)
        for path, digest in plan["pins"].items():
            io.verify(path, digest)
        return author, plan
    own = source.REPORT / "admission.json"
    stopped = trial.read(own)
    assert not stopped["qualified"] and stopped["every_guard_top_action_unchanged"]
    assert min(stopped["actual_closed_bare_target_margin"].values()) >= 0.25
    assert len(stopped["recovered_verified_natural_authors"]) == 4
    assert not (source.REPORT / "results.json").exists()
    pins = (Path(__file__), Path(source.__file__), source.LOCK, source.REPORT / "fit.json", own)
    plan = {
        "pins": {str(p): io.sha(p) for p in pins},
        "parameters": author["parameters"],
        "original_external_protocol": str(source.LOCK),
        "data": "No new optimization examples. The identical never-opened prior external panel can be scored only after the unchanged actual author guard gate and repeated reload check.",
        "algorithm": "Start from original capped BF16 minimum-motion artifact. For protected states exceeding absolute .0625 output drift, project the violated output row to original BF16 logit bin center via minimum-norm correction solely in the stored guard span. Use original observed BF16 centers and exact FP64 guard dot, quantize rne then remeasure actual entire logits. Preserve the blind set; choose first passing of 12 steps by guard, author margins, and dose only.",
        "physical_total_dose_relative_limit": DOSE_TOL,
        "guard_max_absolute_logit_delta": TOLERANCE,
        "maximum_repair_iterations": CAP,
        "normal_author_gate": "Identical to the original author gate. All four actual BF16 margins >=.25 and all guard original top1 retained, three previous author successes kept and at least two validated branch successes naturally recovered.",
        "same_budget_control": "Same signed row permutation as the primary minimum-motion recipe, refit the coefficient only to match the corrected BF16 row energy to .5%.",
    }
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    io.write_json(LOCK, plan)
    return author, plan


def evaluate_bank(model, states):
    return torch.cat(
        [
            model.lm_head(states[j : j + prior.BATCH].to(torch.bfloat16)).float()
            for j in range(0, len(states), prior.BATCH)
        ]
    )


def repair(model, author, initial, rows, guards, original_guard):
    bank, check = prior.representation(model, guards)
    qbank, _ = prior.representation(model, [q["input_ids"] for q in author["train"]])
    if not torch.equal(check, original_guard) or not torch.equal(evaluate_bank(model, bank), original_guard):
        raise ValueError("Captured guard states do not reproduce original the actual full vocabulary")
    ids = author["editable"]
    h = bank.double()
    # Finite guard matrix has full row rank in this locked trial; the dual pinverse
    # chooses the smallest Euclidean edit for each requested guard score adjustment.
    pinv = torch.linalg.pinv(h, rtol=1e-10)
    baseline_ulp_centers = original_guard[:, ids].double()
    target_ids = torch.tensor(rows, device=bank.device)
    latent = initial.double()
    original = model.lm_head.weight[ids].clone()
    original_dose = float((initial.float() - original.float()).square().sum(dtype=torch.float64))
    logs = []
    for j in range(CAP + 1):
        bf16 = latent.to(torch.bfloat16)
        model.lm_head.weight[ids] = bf16
        physical = evaluate_bank(model, bank)
        current = physical[:, ids].double()
        violated = (current - baseline_ulp_centers).abs() > TOLERANCE
        target_logits = evaluate_bank(model, qbank)
        values = target_logits[range(len(target_ids)), target_ids]
        target_logits[range(len(target_ids)), target_ids] = -torch.inf
        margins = values - target_logits.max(-1).values
        rel_dose = (
            float((bf16.float() - original.float()).square().sum(dtype=torch.float64)) / original_dose - 1
        )
        log = {
            "iteration": j,
            "guard_violating_edited_cells": int(violated.sum()),
            "guard_abs_max_full_vocab": float((physical - original_guard).abs().max()),
            "guard_unchanged_top1": bool(torch.equal(physical.argmax(-1), original_guard.argmax(-1))),
            "author_bare_margins": margins.tolist(),
            "physical_total_energy_rel_change": rel_dose,
        }
        logs.append(log)
        print("BF16 guard repair", log, flush=True)
        if (
            not bool(violated.any())
            and abs(rel_dose) <= DOSE_TOL
            and float(margins.min()) >= 0.25
            and log["guard_unchanged_top1"]
            and log["guard_abs_max_full_vocab"] <= TOLERANCE
        ):
            return original, bf16, logs
        if not bool(violated.any()):
            break
        exact_current = h @ bf16.double().T
        step = torch.where(violated, baseline_ulp_centers - exact_current, 0)
        latent = latent + (pinv @ step).T
    return original, None, logs


def placebo(original, candidate, ids):
    rng = torch.Generator(device=candidate.device).manual_seed(source.SEED)
    perm = torch.randperm(candidate.shape[1], device=candidate.device, generator=rng)
    sign = torch.randint(0, 2, (candidate.shape[1],), device=candidate.device, generator=rng) * 2 - 1
    delta = candidate.float() - original.float()
    control, dose = [], {}
    for j, tok in enumerate(ids):
        energy = float(delta[j].square().sum(dtype=torch.float64))
        matched, w, info = trial.long.selection.matched(original[j], delta[j, perm] * sign, energy)
        control.append(w)
        dose[str(tok)] = {"candidate": energy, "shuffled": matched, "match": info}
    return torch.stack(control), dose


def run(author):
    d = trial.read(io.DIRECT_CONFIG)
    scorer = io.prepare_scorer(d["scorer"], d["dataset"])
    spec = author["model"]
    tok = Tokenizer.from_file(str(Path(spec["path"]) / "tokenizer.json"))
    model = trial.prior.load_model(Path(spec["path"]), trial.prior.GPU)
    train = trial.read(Path(author["author_source"]))
    with torch.inference_mode():
        ordinary = trial.native(model, tok, author, author["train_guard"], "guard", scorer)
        _, initial, _, primary_fit, guard, orig_guard, targets = source.solve(model, author, train, ordinary)
        old_fit = trial.read(source.REPORT / "fit.json")
        if primary_fit["certificate"] != old_fit["certificate"] or primary_fit["dose"] != old_fit["dose"]:
            raise ValueError("Original physical minimum-motion candidate could not be reproduced")
        original, updated, logs = repair(model, author, initial, targets, guard, orig_guard)
        io.write_json(
            REPORT / "repair.json",
            {"protocol_sha256": io.sha(LOCK), "iterations": logs, "feasible": updated is not None},
        )
        if updated is None:
            return
        gate, rows = source.actual_gate(model, tok, author, guard, orig_guard, targets, train)
        gate["protocol_sha256"] = io.sha(LOCK)
        io.write_json(WORK / "author_actual.json", {"protocol_sha256": io.sha(LOCK), "rows": rows})
        io.write_json(
            REPORT / "admission.json", gate | {"raw_author_sha256": io.sha(WORK / "author_actual.json")}
        )
        print("unchanged full physical admission", gate, flush=True)
        if not gate["qualified"]:
            return
        control, energies = placebo(original, updated, author["editable"])
        real = {}
        for a, changed in (("candidate", updated), ("shuffled", control)):
            w = model.lm_head.weight.detach().cpu().clone()
            w[author["editable"]] = changed.cpu()
            real[a] = w
        model.lm_head.weight[author["editable"]] = original
        with patch.multiple(trial, REPORT=REPORT, WORK=WORK, LOCK=LOCK):
            checkpoints = {
                a: trial.physical_copy(a, spec, {"lm_head.weight": w}, energies) for a, w in real.items()
            }
            del model
            gc.collect()
            torch.cuda.empty_cache()
            arms = {}
            for arm in ("candidate", "if_teacher", "shuffled"):
                model_spec = spec if arm == "if_teacher" else checkpoints[arm]["model"]
                model = trial.prior.load_model(Path(model_spec["path"]), trial.prior.GPU)
                if sum(x.numel() for x in model.parameters()) != author["parameters"]:
                    raise ValueError("Physical model parameter count differs")
                if arm in real and not torch.equal(model.lm_head.weight.detach().cpu(), real[arm]):
                    raise ValueError("Reload changed actual BF16 readout")
                if arm == "candidate":
                    again, raw = source.actual_gate(model, tok, author, guard, orig_guard, targets, train)
                    again["protocol_sha256"] = io.sha(LOCK)
                    if again != gate or raw != rows:
                        raise ValueError("First loaded model did not reproduce blind admission")
                    io.write_json(REPORT / "reloaded_admission.json", again)
                arms[arm] = trial.record(arm, model, tok, author, scorer)
                del model
                gc.collect()
                torch.cuda.empty_cache()
            trial.analyze(
                arms,
                {
                    "repair_sha256": io.sha(REPORT / "repair.json"),
                    "reloaded_admission_sha256": io.sha(REPORT / "reloaded_admission.json"),
                },
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "run"))
    args = parser.parse_args()
    parent, _ = freeze()
    print("frozen", io.sha(LOCK), flush=True)
    if args.action == "run":
        run(parent)
