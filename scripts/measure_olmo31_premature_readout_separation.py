"""Bound and validate a two-EOS-row edit on matched numeric answers."""

from pathlib import Path

import numpy as np
from scipy.optimize import LinearConstraint, minimize
import torch

from scripts import probe_olmo31_premature_answer_readout as replay
from scripts.ifeval_run import sha, verify, write_json

OUT = replay.REPORT / "readout_separation.json"
TOL = 1e-7


def null_projection(keys):
    _, singular, axes = np.linalg.svd(keys, full_matrices=False)
    return axes[singular > singular[0] * 1e-10]


def minimum_decision_edit(keys, limits):
    frame = null_projection(keys)
    reduced = keys @ frame.T
    sol = minimize(
        lambda w: 0.5 * (w @ w),
        np.zeros(frame.shape[0]),
        jac=lambda w: w,
        constraints=LinearConstraint(reduced, -np.inf, limits),
        method="SLSQP",
        options={"ftol": 1e-12, "maxiter": 200},
    )
    full = frame.T @ sol.x
    overflow = float(np.max(keys @ full - limits))
    if not sol.success or overflow > TOL:
        raise ValueError(f"EOS edit inequalities did not solve: {sol.message}; violation={overflow}")
    return full, overflow


def evaluate(shift, weight, states, events, dose_budget):
    edited = (torch.from_numpy(weight + shift)).bfloat16().double().numpy()
    row_shift = edited - weight
    rel = np.linalg.norm(row_shift, axis=1) / np.linalg.norm(weight, axis=1)
    rows = []
    for key, state in states.items():
        e = events[key]
        eos_logit = np.asarray(e["eos_logits"])
        # Exact row dot product changes for the stored BF16 weights on the witnessed feature.
        # The final BF16 native kernel can add its own rounded output error.
        shifts = row_shift @ state
        margin = float(np.max(eos_logit + shifts) - e["competitor_logit"])
        rows.append({"id": key[0], "kind": key[1], "original_margin": e["margin"],
                     "linearized_new_margin": margin, "eos_row_logit_changes": shifts.tolist()})
    return {"relative_row_l2": rel.tolist(), "under_both_row_norm_caps": bool(np.max(rel) <= dose_budget),
            "predictions": rows}


def measure(role, plan):
    evidence = replay.REPORT / f"{role}.json"
    saved = replay.read(evidence)
    verify(replay.LOCK, saved["protocol_sha256"])
    weights_path = replay.WORK / f"{role}.pt"
    verify(weights_path, saved["states_sha256"])
    store = torch.load(weights_path, weights_only=True)
    weight = store["eos_rows"].double().numpy()
    states = {(r["id"], r["kind"]): r["rows"][-1].double().numpy() for r in store["states"]}
    events = {(r["id"], r["kind"]): r["trajectory"][-1] for r in saved["events"]}
    threshold = plan["criterion"]["competitive_flip_buffer"]
    cap = plan["criterion"]["maximum_eos_row_relative_l2"]
    uids = [r["id"] for r in plan["examples"]]
    groups = {r["id"]: r for r in plan["guards"]}
    guards = [uid for uid, entry in groups.items() if not entry["short"]]
    pair_geometry = []
    wrong = [(uid, "wrong") for uid in uids]
    positive = [(uid, "exact_gold_substitution") for uid in uids]
    correct_paths = [(uid, "guard") for uid in groups]
    if any(events[key]["winner"] not in plan["stops"] for key in wrong + positive + correct_paths):
        raise ValueError("Some baseline contrast states do not choose EOS")
    for bad, good in zip(wrong, positive, strict=True):
        x, y = states[bad], states[good]
        drop = events[bad]["margin"] + threshold
        row = plan["stops"].index(events[bad]["eos"])
        # Preserving the complete gold-prefix EOS logit implies delta dot (x-y) = delta dot x.
        bound = drop / np.linalg.norm(x - y) / np.linalg.norm(weight[row])
        pair_geometry.append({"id": bad[0], "head_hidden_cosine": float((x @ y) / np.linalg.norm(x)
                                                                       / np.linalg.norm(y)),
                              "pair_difference_l2": float(np.linalg.norm(x - y)),
                              "exact_gold_logit_preservation_minimum_relative_l2": float(bound),
                              "eos_row": plan["stops"][row]})
    frame = null_projection(np.stack([states[k] for k in positive + correct_paths]))
    X = np.stack([states[k] for k in wrong])
    X = X - (X @ frame.T) @ frame
    limits = -np.array([events[key]["margin"] + threshold for key in wrong])
    exact = X.T @ np.linalg.solve(X @ X.T, limits)
    exact_probe = evaluate(exact, weight, states, events, cap)
    for_test = [(uid, "guard") for uid in guards[::2]]
    fits = []
    for held in [None, *uids]:
        targets = [key for key in wrong if key[0] != held]
        guards_fit = [key for key in positive if key[0] != held] + for_test
        fit = [(states[k], -(events[k]["margin"] + threshold)) for k in targets]
        # Preserve the correct EOS decision with a positive buffer, or preserve the measured
        # margin if the original comparison already has less than the buffer.
        fit.extend((-states[k], max(0.0, events[k]["margin"] - threshold)) for k in guards_fit)
        keys, bound = zip(*fit, strict=True)
        delta, overflow = minimum_decision_edit(np.stack(keys), np.array(bound))
        metrics = evaluate(delta, weight, states, events, cap)
        predictions = metrics["predictions"]
        in_exp = set(targets + guards_fit)
        fits.append({
            "held_out_paired_question": held, "worst_true_linear_constraint_violation": overflow,
            "relative_row_l2": metrics["relative_row_l2"],
            "under_both_row_norm_caps": metrics["under_both_row_norm_caps"],
            "wrong_prefixes_flipped": [r["id"] for r in predictions
                                       if r["kind"] == "wrong" and r["linearized_new_margin"] < 0],
            "correct_prefixes_flipped": [r["id"] for r in predictions
                                         if r["kind"] == "exact_gold_substitution" and r["linearized_new_margin"] < 0],
            "ordinary_guard_flips": [r["id"] for r in predictions
                                     if r["kind"] == "guard" and r["linearized_new_margin"] < 0],
            "predictions": [r | {"used_in_fit": (r["id"], r["kind"]) in in_exp} for r in predictions],
        })
    return {"native_replay_sha256": sha(evidence), "pair_geometry": pair_geometry,
            "exact_all_guard_projection": exact_probe, "decision_only_protection_fits": fits}


def main():
    p = replay.checked()
    torch.set_num_threads(2)
    roles = {r: measure(r, p) for r in ("code31", "fixed_masked")}
    result = {
        "readout_protocol_sha256": sha(replay.LOCK), "analysis_source_sha256": sha(Path(__file__)),
        "method": "Four numeric-sibling comparisons and 25 real correct terminal guards. Optimize a shared "
                  "additive direction for both EOS rows. Measure exact-logit and decision-only protection separately. "
                  "The closed-form dot products use rounded physical row values but keep the original hidden states "
                  "fixed. They do not measure outputs from a saved model or replace an independent generation run.",
        "roles": roles,
    }
    write_json(OUT, result)
    for r, values in roles.items():
        print(r, "exact L2", values["exact_all_guard_projection"]["relative_row_l2"], flush=True)
        for row in values["decision_only_protection_fits"]:
            print(row["held_out_paired_question"], row["relative_row_l2"], "wrong",
                  row["wrong_prefixes_flipped"], "correct", row["correct_prefixes_flipped"],
                  "guards", row["ordinary_guard_flips"], flush=True)


if __name__ == "__main__":
    main()
