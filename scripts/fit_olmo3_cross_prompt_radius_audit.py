"""Distinguish a bounded fit from an unconstrained fit rejected after rounding."""

import argparse
import fcntl
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.optimize import minimize
import torch

from scripts import fit_olmo3_cross_prompt_rival_balance as rival
from scripts import olmo3_cross_prompt_action_transfer as panel
from scripts import olmo3_execution_panel_fit as solver
from scripts.ifeval_run import sha, verify, write_json


REPORT = rival.ROOT / "radius_audit"
WORK = rival.ROOT_WORK / "radius_audit"
LOCK = REPORT / "fitting_protocol.json"
REQUESTED, PRIMAL, STRESS = 0.14, 0.137, 0.20


def freeze():
    if LOCK.exists():
        config = panel.READ(LOCK)
        for p,digest in config["pins"].items():
            verify(p, digest)
        return config
    preceding = rival.REPORT/"fitting.json"
    base_config = rival.freeze()
    if panel.READ(preceding)["published"]:
        raise ValueError("The bounded diagnostic follows the two-sided max-row rejection")
    sources = (panel.LOCK, rival.LOCK, preceding, Path(__file__), Path(rival.__file__))
    config = base_config | {"pins": {str(p): sha(p) for p in sources},
              "requested_limit": REQUESTED, "pre_rounding_radius": PRIMAL, "max_row_change": STRESS,
              "scope": "Try the explicit row norm ball at the previous budget first. On failure evaluate "
                       "separately labeled stress arms at 20%, without selecting by holdout outcomes."}
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
    write_json(LOCK, config)
    return config


def bounded_dual(active, states, scores, rows, radii):
    keys = np.asarray(list(active), dtype=int)
    pos, win, lose = keys.T
    incidence = (np.eye(rows+1)[win,:rows] - np.eye(rows+1)[lose,:rows]).T
    h = states[pos]
    gram = h @ h.T
    blocks = gram[None,:,:] * incidence[:,:,None] * incidence[:,None,:]
    rhs = np.asarray(list(active.values())) - scores[pos,win] + scores[pos,lose]

    def values(dual):
        products = blocks @ dual
        norm = np.sqrt(np.maximum(products @ dual, 0.0))
        scale = np.minimum(1.0, radii / np.maximum(norm, 1e-20))
        return products, norm, scale

    def objective(dual):
        products, norm, scale = values(dual)
        support = np.sum((scale - 0.5*scale**2) * norm**2)
        return float(support - rhs @ dual), scale @ products - rhs

    result = minimize(objective, np.zeros(len(keys)), jac=True, method="L-BFGS-B",
                      bounds=[(0.0,None)]*len(keys), options={"ftol": 1e-12, "gtol": 1e-7, "maxiter": 1500})
    _, norm, scale = values(result.x)
    dual_norm = np.linalg.norm(result.x)
    if dual_norm > 0 and (rhs @ result.x - radii @ norm) / dual_norm > 1e-6:
        raise ValueError("The active margin system has a separating certificate at the conservative radius")
    if not np.isfinite(result.x).all():
        raise ValueError(f"Nonfinite bounded-dual iterate: {result.message}")
    direction = (incidence * result.x) @ h
    return torch.from_numpy((scale[:,None] * direction).astype(np.float32))


def fit(plan, device):
    config = freeze()
    unmodified = solver.fit_frames
    ordinary_constraint = solver.constraint_solve
    outcome = {"trusted_radius": config["requested_limit"], "stress_radius": config["max_row_change"]}

    def try_radius(frames, anchor, ids, settings):
        if solver.constraint_solve is not ordinary_constraint:
            return unmodified(frames, anchor, ids, settings)
        bounds = anchor.float().norm(dim=1).double().cpu().numpy()*config["pre_rounding_radius"]
        try:
            with patch.object(solver, "constraint_solve", lambda a,s,x,r: bounded_dual(a,s,x,r,bounds)):
                result = unmodified(frames, anchor, ids, settings | {"row_relative_limit": config["requested_limit"]})
            outcome["trusted_fit"] = {"status": "pass", "passes": result[1]}
            return result
        except ValueError as issue:
            outcome["trusted_fit"] = {"status": "fail", "reason": str(issue)}
            return unmodified(frames, anchor, ids, settings)

    with patch.multiple(rival, REPORT=REPORT, WORK=WORK, LOCK=LOCK, freeze=lambda: config), patch.object(
        solver, "fit_frames", try_radius
    ):
        rival.fit(plan, device)
    write_json(REPORT/"radius_result.json", outcome | {"fitting_protocol_sha256": sha(LOCK)})
    print(outcome, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("operation", choices=("fit","register","score","compare"))
    cli.add_argument("--gpu", type=int, default=0)
    cli.add_argument("--subset", choices=("support","holdout","old_repairs"))
    args = cli.parse_args()
    plan = panel.freeze()
    if args.operation == "fit":
        freeze()
    if args.operation in ("register","compare"):
        with patch.multiple(panel, REPORT=REPORT, WORK=WORK, OUTCOME_LOCK=REPORT/"holdout_registration.json"):
            panel.register() if args.operation == "register" else panel.compare(plan)
    else:
        with (panel.old.prior.CORE.panel.WORK.parent/f"cuda{args.gpu}.lease").open("r+") as lease:
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
            device = torch.device(f"cuda:{args.gpu}")
            torch.cuda.set_device(device)
            torch.set_float32_matmul_precision("highest")
            if args.operation == "fit":
                fit(plan, device)
            else:
                with patch.multiple(panel, REPORT=REPORT, WORK=WORK, OUTCOME_LOCK=REPORT/"holdout_registration.json"):
                    registered = panel.register()
                    if args.subset == "holdout" and args.gpu != registered["gpu"]:
                        raise ValueError("Holdout card differs from the registration")
                    panel.evaluate(plan, args.subset, device, registered["roles"])
