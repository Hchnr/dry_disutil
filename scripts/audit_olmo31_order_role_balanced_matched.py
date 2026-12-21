"""Test balanced detectors at fixed physical BF16 weight budgets."""

import argparse
from pathlib import Path

import numpy as np
import torch

from scripts import audit_olmo31_order_role_depth as depth
from scripts import eval_olmo31_order_role_balanced_transport as evaluation
from scripts.ifeval_run import sha, write_json

fit, study, REPORT, WORK = depth.fit, depth.study, depth.REPORT.parent, depth.WORK.parent
LOCK = REPORT / "matched_frobenius_protocol.json"


def result_path(role):
    return REPORT / f"{role}_matched_candidate.json"


def freeze():
    if LOCK.exists():
        return study.leases.pinned(LOCK)
    refs = (Path(__file__), Path(fit.__file__), Path(depth.__file__), fit.LOCK, evaluation.LOCK,
            *(fit.candidate_path(role) for role in fit.ARMS))
    setting = {"pins": {str(p): sha(p) for p in refs}, "matrix_budgets": [.01, .025, .04, .054],
               "scope": "Refit the identical detectors from pinned source activations. Normalize each "
                        "dose using the original observed BF16 displacement and record its actual budget. "
                        "No independent candidate outcomes are involved in the amplitude comparison."}
    write_json(LOCK, setting)
    return setting


@torch.inference_mode()
def fit_matched(arm, gpu):
    dest = result_path(arm)
    if dest.exists():
        return study.leases.pinned(dest)
    plan, control = fit.freeze(), freeze()
    rows = study.READ(Path(fit.design.freeze()["source"]))
    ref = study.leases.pinned(fit.capture.capture_path("fixed_masked"))
    native = ref["rows"]
    if [q["id"] for q in native] != [q["id"] for q in rows]:
        raise ValueError("Matched dose must use the original source geometry")
    prior = study.leases.pinned(fit.candidate_path(arm))
    scale = prior["trials"][0]["relative_F"] / prior["trials"][0]["dose"]
    doses = [ratio / scale for ratio in control["matrix_budgets"]]
    spec = study.freeze()["models"]["fixed_masked"]
    refs = [LOCK]
    with study.leases.gpu_lease(gpu) as device:
        torch.use_deterministic_algorithms(True)
        torch.set_float32_matmul_precision("highest")
        states = fit.old.open_arrays(ref, device)
        guards, archived = fit.old.guard_bank({"guard_samples": plan["guards"]}, device)
        guard_basis = fit.row_space(guards["inner"].double())
        pos, neg, frames, _ = depth.indices(rows, device)
        z = states["inner"].double()
        if arm == "student":
            donor = z[pos] - z[neg]
        else:
            roles = fit.design.old.MODELS[1:]
            teachers = [fit.old.open_arrays(study.leases.pinned(fit.capture.capture_path(r)), device)["inner"].double()
                        for r in roles]
            donor = .5 * sum(t[pos] - t[neg] for t in teachers)
        if arm == "permuted_teacher":
            control_ids = torch.randperm(z.shape[1], generator=torch.Generator().manual_seed(plan["random_seed"]))
            donor = donor.index_select(1, control_ids.to(device))
        axis, basis = fit.role_axis(z[pos], z[neg], donor, frames, guard_basis, plan["ridge"])
        if abs(float(axis.norm()) - prior["full_fit"]["axis_l2"]) > 1e-9:
            raise ValueError("The re-fit did not reconstruct the originally recorded axis norm")
        model = fit.old.Geometry(spec, device)
        entries, best, status, output = fit.physical_trials(
            model, states, guards, archived, native, pos, neg, axis, plan | {"doses": doses})
        scored = {"role": arm, "gpu": gpu, "trials": entries, "status": status, "basis": basis,
                  "eligible": best is not None}
        if best is not None:
            axes = WORK / f"{arm}_matched_axes.npz"
            np.savez(axes, read_axis=axis.cpu().numpy(), output_axis=output.cpu().numpy())
            refs.append(axes)
            scored["selected"] = best[2]
            scored["model"] = fit.old.gate.prior.export(spec, model.name, best[1], (WORK / f"{arm}_matched").resolve())
    scored["pins"] = {str(p): sha(p) for p in refs}
    write_json(dest, scored)
    print(arm, entries, flush=True)
    return scored


@torch.inference_mode()
def evaluate(arm, panels, gpu):
    candidate = result_path(arm)
    physical = study.leases.pinned(candidate)
    if "model" not in physical:
        raise ValueError(f"The matched-dose {arm} did not yield a physical source candidate")
    plan, frozen = study.freeze(), evaluation.freeze()
    role = f"{arm}_matched"
    configured = plan | {"models": plan["models"] | {role: physical["model"]}}
    refs = (candidate, LOCK, evaluation.LOCK, study.LOCK)
    with study.leases.gpu_lease(gpu) as device:
        torch.use_deterministic_algorithms(True)
        torch.set_float32_matmul_precision("highest")
        model, tok = study.open_role(configured, role, device)
        for panel in panels:
            path = evaluation.path(role, panel)
            if path.exists():
                study.leases.pinned(path)
                continue
            rows, cases = evaluation.collect_panel(model, tok, panel, plan["stops"], frozen)
            write_json(path, {"pins": {str(p): sha(p) for p in (*refs, cases)}, "panel": panel,
                              "role": role, "gpu": gpu, "results": rows})
            print(role, panel, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("freeze", "fit", "evaluate"))
    cli.add_argument("--arm", choices=fit.ARMS, default="teacher")
    cli.add_argument("--panels", nargs="+", choices=evaluation.PANELS, default=["source"])
    cli.add_argument("--gpu", type=int, default=0)
    options = cli.parse_args()
    if options.action == "freeze":
        freeze()
    elif options.action == "fit":
        fit_matched(options.arm, options.gpu)
    else:
        evaluate(options.arm, options.panels, options.gpu)
