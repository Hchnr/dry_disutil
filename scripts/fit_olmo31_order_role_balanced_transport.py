"""Fit a low-rank role transport from word-balanced teacher contrasts."""

import argparse
from pathlib import Path

import numpy as np
import torch

from scripts import audit_olmo31_order_role_balanced_source as capture
from scripts import fit_olmo31_order_role_contrast as old
from scripts.ifeval_run import sha, write_json

design, study, REPORT, WORK = capture.design, capture.study, capture.REPORT, capture.WORK
LOCK = REPORT / "map_protocol.json"
ARMS = ("teacher", "student", "permuted_teacher")


def candidate_path(arm):
    return REPORT / f"{arm}_candidate.json"


def freeze():
    if LOCK.exists():
        return study.leases.pinned(LOCK)
    design.freeze()
    refs = (Path(__file__), Path(old.__file__), design.LOCK, old.LOCK, old.gate.old.source.OUT,
            *(capture.capture_path(role) for role in design.old.MODELS))
    spec = {"pins": {str(p): sha(p) for p in refs}, "guards": 192, "ridge": .02, "min_loading": .15,
            "relative_F_cap": .055, "doses": [.5, .75, 1., 1.25, 1.5, 2.], "margin": .25,
            "random_seed": 202612201328,
            "scope": "A common role detector uses the mean of the two teachers' paired latent differences. "
                     "Use the student states to set its scale, with matched student-only and fixed Coordinate-"
                     "permutation controls. Null archived guard states and source-frame midpoint shifts. "
                     "Leave one whole frame or family out for validation. BF16 source trials determine dose; "
                     "no independent states, answers, or runs are inputs."}
    write_json(LOCK, spec)
    return spec


def row_space(states, tolerance=1e-8):
    _, singular, right = torch.linalg.svd(states, full_matrices=False)
    return right[singular > singular[0] * tolerance]


def residual(value, basis):
    return value - (value @ basis.T) @ basis


def role_axis(positive, negative, donor, frame_ids, guard_basis, ridge):
    """Map balanced signed contrasts while protecting frame-level neutral offsets."""
    midpoint = (positive + negative) / 2
    frame_centers = torch.stack([midpoint[frame_ids == k].mean(0) for k in frame_ids.unique()])
    shifts = residual(frame_centers - midpoint.mean(0), guard_basis)
    frame_basis = row_space(shifts)
    directions = residual(residual(donor, guard_basis), frame_basis)
    donor_basis = row_space(directions)
    z = torch.cat((positive, negative)) @ donor_basis.T
    target = torch.cat((z.new_ones(len(positive)), z.new_zeros(len(negative))))
    gram = z.T @ z
    penalty = ridge * z.square().sum() / len(z)
    system = gram + torch.eye(len(gram), device=z.device, dtype=z.dtype) * penalty
    axis = torch.linalg.solve(system, z.T @ target) @ donor_basis
    return axis, {"donor_rank": len(donor_basis), "frame_shift_rank": len(frame_basis),
                  "projected_energy": float(directions.square().sum() / donor.square().sum())}


def validate_detector(positive, negative, donor, frames, families, guard_basis, ridge):
    validation = {}
    for group, ids in (("frame", frames), ("family", families)):
        result = []
        for code in ids.unique():
            train = ids != code
            axis, _ = role_axis(positive[train], negative[train], donor[train], frames[train], guard_basis, ridge)
            p, n = positive[~train] @ axis, negative[~train] @ axis
            result.append({"group": int(code), "pairs": len(p), "pair_ordered": int((p > n).sum()),
                           "index_above_half": int((p > .5).sum()), "scan_below_half": int((n <= .5).sum()),
                           "index_median": float(torch.median(p)), "scan_median": float(torch.median(n))})
        validation[group] = result
    return validation


def physical_trials(geometry, states, guards, archived, rows, pos, neg, axis, plan):
    base = geometry.infer(states, geometry.weight)
    native = torch.tensor([q["native"] for q in rows], device=base.device)
    if not torch.equal(base.argmax(1), native) or not torch.equal(
        geometry.infer(guards, geometry.weight).argmax(1), archived
    ):
        raise ValueError("Unedited geometry diverged from the native source or guard capture")
    desired = torch.tensor([q["choice_ids"][q["mode"] == "scan"] for q in rows], device=base.device)
    originally_right = native == desired
    strength = states["inner"].double() @ axis
    requests = [(i, rows[i]["choice_ids"][0], rival) for i in pos.tolist()
                if strength[i] >= plan["min_loading"] and not originally_right[i]
                for rival in rows[i]["top_ids"][:4] if rival != rows[i]["choice_ids"][0]]
    if not requests:
        return [], None, "No eligible positive loading", None
    i, action, rivals = torch.as_tensor(requests, device=base.device).T
    grad = geometry.gradients(states, i, action, rivals) * strength[i, None]
    rhs = (plan["margin"] + base[i, rivals] - base[i, action]).double()
    output, status = old.positive_min_norm(grad, rhs)
    outer = (output[:, None] * axis[None]).float()
    weight32 = geometry.weight.float()
    scale = weight32.norm()
    trials, best = [], None
    for dose in plan["doses"]:
        edited = (weight32 + dose * outer).bfloat16()
        shift = float((edited.float() - weight32).norm() / scale)
        if shift > plan["relative_F_cap"]:
            trials.append({"dose": dose, "relative_F": shift, "within_cap": False})
            continue
        pred = geometry.infer(states, edited).argmax(1)
        protected = geometry.infer(guards, edited).argmax(1)
        hit = pred == desired
        stats = {"dose": dose, "relative_F": shift, "within_cap": True, "index": int(hit[pos].sum()),
                 "scan": int(hit[neg].sum()), "new_index": int((hit[pos] & ~originally_right[pos]).sum()),
                 "source_lost": int((~hit & originally_right).sum()), "guards_kept": int((archived == protected).sum())}
        trials.append(stats)
        if stats["new_index"] and not stats["source_lost"] and stats["guards_kept"] == len(archived):
            key = (stats["new_index"], -shift)
            if best is None or key > best[0]:
                best = key, edited.cpu(), stats
    return trials, best, status, output


@torch.inference_mode()
def run(arm, gpu):
    dest = candidate_path(arm)
    if dest.exists():
        return study.leases.pinned(dest)
    plan = freeze()
    inputs = {role: study.leases.pinned(capture.capture_path(role)) for role in design.old.MODELS}
    ref = inputs["fixed_masked"]
    rows = ref["rows"]
    if any([q["id"] for q in v["rows"]] != [q["id"] for q in rows] for v in inputs.values()):
        raise ValueError("Teacher and student capture identities differ")
    refs = [LOCK]
    spec = study.freeze()["models"]["fixed_masked"]
    with study.leases.gpu_lease(gpu) as device:
        torch.use_deterministic_algorithms(True)
        torch.set_float32_matmul_precision("highest")
        states = old.open_arrays(ref, device)
        guards, archived = old.guard_bank({"guard_samples": plan["guards"]}, device)
        guard_basis = row_space(guards["inner"].double())
        pairs = {(q["family"], q["style"], q["mode"]): i for i, q in enumerate(rows)}
        keys = sorted((family, style) for family, style, mode in pairs if mode == "index")
        family_index = {name: i for i, name in enumerate(sorted({family for family, _ in keys}))}
        frames = torch.tensor([i for _, i in keys], device=device)
        groups = torch.tensor([family_index[f] for f, _ in keys], device=device)
        pos, neg = (torch.tensor([pairs[f, s, m] for f, s in keys], device=device) for m in design.MODES)
        z = states["inner"].double()
        if arm == "student":
            donor = z[pos] - z[neg]
        else:
            teachers = [old.open_arrays(inputs[r], device)["inner"].double() for r in design.old.MODELS[1:]]
            donor = .5 * sum(t[pos] - t[neg] for t in teachers)
        if arm == "permuted_teacher":
            control = torch.randperm(z.shape[1], generator=torch.Generator().manual_seed(plan["random_seed"]))
            donor = donor.index_select(1, control.to(device))
        axis, stats = role_axis(z[pos], z[neg], donor, frames, guard_basis, plan["ridge"])
        validation = validate_detector(z[pos], z[neg], donor, frames, groups, guard_basis, plan["ridge"])
        fit_summary = {"index_median": float(torch.median(z[pos] @ axis)),
                       "scan_median": float(torch.median(z[neg] @ axis)),
                       "axis_l2": float(axis.norm()),
                       "max_archived_loading": float((guards["inner"].double() @ axis).abs().max())}
        geometry = old.Geometry(spec, device)
        physical, best, status, output = physical_trials(geometry, states, guards, archived, rows, pos, neg, axis, plan)
        result = {"role": arm, "gpu": gpu, "basis": stats, "validation": validation, "full_fit": fit_summary,
                  "trials": physical, "status": status, "eligible": best is not None}
        if best is not None:
            axes = WORK / f"{arm}_axes.npz"
            np.savez(axes, read_axis=axis.cpu().numpy(), output_axis=output.cpu().numpy())
            refs.append(axes)
            result["selected"] = best[2]
            result["model"] = old.gate.prior.export(spec, geometry.name, best[1], (WORK / arm).resolve())
    result["pins"] = {str(p): sha(p) for p in refs}
    write_json(dest, result)
    print(arm, result["basis"], result["full_fit"], result["trials"], flush=True)
    print("cross folds", {k: sum(a["pair_ordered"] for a in v) for k, v in validation.items()}, flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=("freeze", *ARMS))
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()
    if args.role == "freeze":
        freeze()
    else:
        run(args.role, args.gpu)
