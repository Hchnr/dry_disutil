"""Hard-project code readout updates away from frozen arithmetic head directions."""

import argparse
import fcntl
from pathlib import Path
from unittest.mock import patch

import torch
from safetensors.torch import save_file

from scripts import fit_olmo31_competition_guard as baseline
from scripts.ifeval_run import sha, verify, write_json

PROGRAM, SOLVER, GUARD = baseline.program, baseline.solver, baseline.guard
READ, SAVE = baseline.READ, baseline.SAVE
REPORT, WORK = baseline.REPORT / "projected_axes", baseline.WORK / "projected_axes"
LOCK, RESULT = REPORT / "protocol.json", REPORT / "result.json"
ROLE, GPU, AXES = "program_projected_math_axes", 0, (514, 256)
SPECTRUM = baseline.REPORT / "math_guard_spectrum.json"
GEOMETRY = baseline.REPORT / "math_code_head_subspaces.json"


def freeze():
    source, inherited = baseline.freeze()
    verify(baseline.LOCK, READ(SPECTRUM)["construction_protocol_sha256"])
    curves = READ(GEOMETRY)
    verify(baseline.LOCK, curves["protocol_sha256"])
    expected = {
        str(a): next(c["math_energy_removed"] for c in curves["curves"] if c["removed_axes"] == a)
        for a in AXES
    }
    files = (
        Path(__file__),
        Path(baseline.__file__),
        Path(SOLVER.__file__),
        Path("src/drydistill/ffn_margin_floor.py"),
        baseline.LOCK,
        SPECTRUM,
        GEOMETRY,
    )
    plan = inherited | {
        "pins": {str(p): sha(p) for p in files},
        "role": ROLE,
        "axes_order": list(AXES),
        "math_cumulative_energy": expected,
        "energy_tolerance": 2e-6,
        "required_hard_math": 36272,
        "required_body_actions": 49,
        "required_protected_code": 1728,
        "scope": "Use the same old developmental paths and frozen hard guards of the competition experiment. "
        "Orthogonally remove the 514 dominant hard-math input directions in FP64 from every continuous "
        "row update. Recompute all BF16 hard guards using original features. Only a demonstrated failure "
        "of the original bounded hard feasibility procedure opens rank-256 fallback; the unforced source "
        "quality gate and all prospective evaluation cannot choose between the two projections.",
    }
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
    with (WORK / "freeze.lease").open("a") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX)
        if LOCK.exists() and READ(LOCK) != plan:
            raise ValueError("Frozen hard projection settings or evidence have changed")
        if not LOCK.exists():
            write_json(LOCK, plan)
    return source, plan


def exact_trajectory_mass(plan, device):
    old = [span for group in GUARD.track.GROUPS for span in plan["archived_math"][group]["spans"]]
    new = [span for group in baseline.GROUPS for span in plan["capture"][group]["spans"]]
    return torch.cat(
        [torch.full((s["states"],), 1 / s["states"], dtype=torch.float64, device=device) for s in old + new]
    )


def basis_for(plan, math, hard):
    mass = exact_trajectory_mass(plan, math.device)
    if len(mass) != len(math) or int(hard.sum()) != plan["required_hard_math"]:
        raise ValueError("The 36,272 hard arithmetic states no longer align with trajectory weighting")
    scale = mass[hard]
    vectors = torch.nn.functional.normalize(math[hard].double(), dim=-1)
    x = vectors * (scale / scale.sum()).sqrt().unsqueeze(1)
    covariance = x.T @ x
    energy, axes = torch.linalg.eigh(covariance)
    q = axes[:, -max(AXES) :].flip(1).contiguous()
    actual = {str(n): float(energy[-n:].sum() / energy.sum()) for n in AXES}
    if any(
        abs(actual[key] - value) > plan["energy_tolerance"]
        for key, value in plan["math_cumulative_energy"].items()
    ):
        raise ValueError(
            f"The FP64 covariance disagrees with the already measured hard-math eigenspectrum: {actual}"
        )
    error = float((q.T @ q - torch.eye(q.shape[1], dtype=q.dtype, device=q.device)).abs().max())
    if error > 1e-10:
        raise ValueError("The extracted arithmetic projection basis is not orthonormal")
    return q, {
        "energy_by_removed_axes": actual,
        "orthogonality_max_abs": error,
        "hard_trajectories": float(scale.sum()),
        "summary_sha256": sha(SPECTRUM),
    }


def project(v, q):
    return v - (v @ q) @ q.T


def fit_once(plan, model, code, changes, all_states, hard, head, rows, logits, ids, desired, floor, q):
    original = head[rows].clone()
    continuous = []

    def solve(active, states, ridge):
        at = torch.tensor([k[0] for k in active], device=states.device)
        x = states.index_select(0, at).double()
        scale = x.norm(dim=-1).clamp_min(1e-12)
        x /= scale.unsqueeze(1)
        keep = project(x, q)
        direction = torch.stack([v[0] for v in active.values()])
        margin = torch.tensor([v[1] for v in active.values()], device=states.device, dtype=torch.float64)
        raw, chosen = SOLVER.margin_floor_update(x, keep, scale, direction, margin, ridge)
        delta = project(raw.double(), q).float()
        continuous[:] = [delta]
        return delta, chosen

    with patch.object(SOLVER, "solve", solve):
        selected, trials = baseline.fit_rows(
            plan, all_states, len(code), changes, hard, head, rows, logits, ids, desired, floor, None
        )
    written = head[rows].clone()
    actual = (written.float() - original.float()).double()
    delta_norm = actual.norm()
    projected_component = actual @ q
    row_fraction = projected_component.norm(dim=1) / actual.norm(dim=1).clamp_min(1e-20)
    record = {
        "removed_axes": q.shape[1],
        "eligible": selected is not None,
        "trials": trials,
        "hard_check_budget": {
            "rounds": plan["rounds"],
            "relative_BF16_row_norm_limit": plan["max_relative_row_norm"],
        },
        "physical_leakage": {
            "whole_row_delta_l2": float(delta_norm),
            "absolute_projected_delta_l2": float(projected_component.norm()),
            "fraction_projected_delta_l2": float(projected_component.norm() / delta_norm.clamp_min(1e-20)),
            "max_per_row_projected_delta_l2_fraction": float(row_fraction.max()),
            "changes_in_BF16_coefficients": int(
                (written.view(torch.int16) != original.view(torch.int16)).sum()
            ),
            "pre_rounding_fraction_projected_delta_l2": (
                float((continuous[-1].double() @ q).norm() / continuous[-1].double().norm().clamp_min(1e-20))
                if continuous
                else 0.0
            ),
        },
    }
    head[rows] = original
    return selected, record


@torch.inference_mode()
def fit(source, plan, device):
    if RESULT.exists():
        verify(LOCK, READ(RESULT)["protocol_sha256"])
        return
    cases, archive, verified, _ = PROGRAM.source_records()
    examples, choices, interventions = PROGRAM.code_targets(plan, cases, archive, verified)
    model, tok = PROGRAM.branch.load(source, device)
    code, needed, changes, support = PROGRAM.code_states(model, source, examples, choices, interventions)
    math, mass, hard_math, spans, witness = baseline.arithmetic_states(plan, device)
    if (
        int(changes.sum()) != plan["required_body_actions"]
        or int((~changes).sum()) != plan["required_protected_code"]
        or len(support) != 39
    ):
        raise ValueError("The earlier 49 verified code actions and 1,728 guards changed")
    all_states = torch.cat((code, math))
    head = model.lm_head.weight
    rows = torch.tensor(support, device=device)
    logits, ids = SOLVER.full_competition(all_states, head, rows)
    winners = SOLVER.winner_positions(logits, ids)
    split = len(all_states) - len(witness)
    if (
        not torch.equal(winners[: len(code)][~changes], needed[~changes])
        or not torch.equal(logits[split:, :-1], witness[:, :-4])
        or not torch.equal(ids[split:, -1], witness[:, -2].long())
        or not torch.equal(logits[split:, -1], witness[:, -1])
        or not torch.equal(winners[split:], witness[:, -4].long())
    ):
        raise ValueError("Native original B8 choice or competition baseline changed")
    q, information = basis_for(plan, math, hard_math)
    desired = torch.cat((needed, winners[len(code) :]))
    hard = torch.cat((torch.ones_like(changes), hard_math))
    floor = torch.zeros(len(all_states), device=device)
    floor[: len(code)][changes] = plan["target_body_margin"]
    history, candidate = [], None
    for rank in AXES:
        candidate, trial = fit_once(
            plan, model, code, changes, all_states, hard, head, rows, logits, ids, desired, floor, q[:, :rank]
        )
        history.append(trial)
        print(
            "projection result",
            rank,
            trial["eligible"],
            trial["trials"][-1],
            trial["physical_leakage"],
            flush=True,
        )
        if candidate is not None:
            break
    result = {
        "protocol_sha256": sha(LOCK),
        "role": ROLE,
        "admitted": False,
        "projection_basis": information,
        "trials": history,
        "body_choices": int(changes.sum()),
        "protected_code": int((~changes).sum()),
        "hard_math": int(hard_math.sum()),
        "all_math": len(math),
        "new_strict_arithmetic": sum(s["strict"] for s in spans),
        "new_native_B8_states_exact": len(witness),
        "support": support,
    }
    if candidate is not None:
        head[rows] = candidate
        score, native = PROGRAM.evaluate_source(model, tok, source, cases, archive)
        count = sum(x["after"] for x in score.values())
        admit = count >= 14 and not any(x["losses"] for x in score.values())
        risk = baseline.observed_risk(math, mass, logits, ids, head, rows, plan["gap_scale"])
        raw, native_weights = WORK / "free_source.json", WORK / "projected_rows.safetensors"
        SAVE(raw, native)
        save_file(
            {"row_ids": rows.cpu(), "rows": candidate.cpu()},
            str(native_weights),
            metadata={"protocol_sha256": sha(LOCK)},
        )
        result |= {
            "admitted": admit,
            "source_code": score,
            "source_code_count": count,
            "source_code_raw": str(raw),
            "source_code_raw_sha256": sha(raw),
            "weights": str(native_weights),
            "weights_sha256": sha(native_weights),
            "arithmetic_risk": risk,
            "removed_axes": history[-1]["removed_axes"],
        }
        print("free source", count, admit, risk, flush=True)
    write_json(RESULT, result)


def export():
    trial = REPORT / f"{ROLE}.json"
    if not READ(RESULT)["admitted"]:
        raise ValueError("No projected candidate met the original mandatory source gates")
    write_json(trial, READ(RESULT))
    with patch.multiple(baseline, REPORT=REPORT, WORK=WORK, LOCK=LOCK):
        baseline.export(ROLE)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("freeze", "fit", "export"))
    args = cli.parse_args()
    source, plan = freeze()
    if args.stage == "freeze":
        print(sha(LOCK), AXES, flush=True)
    elif args.stage == "export":
        export()
    else:
        torch.set_num_threads(4)
        torch.backends.cuda.matmul.allow_tf32 = False
        with (PROGRAM.dev.ROOT_WORK / f"cuda{GPU}.lease").open("a") as lease:
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
            device = torch.device("cuda", GPU)
            torch.cuda.set_device(device)
            fit(source, plan, device)


if __name__ == "__main__":
    main()
