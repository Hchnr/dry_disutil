"""Test frozen role transports on new function bodies, continuations, and utility."""

import argparse
from pathlib import Path

import torch

from scripts import eval_olmo31_order_role_regression as regression
from scripts import fit_olmo31_order_role_balanced_transport as fit
from scripts import olmo31_order_role_blind_cases as blind
from scripts.ifeval_run import sha, write_json

design, study, REPORT = fit.design, fit.study, fit.REPORT
OLD = design.old.REPORT
LOCK = REPORT / "evaluation_protocol.json"
MODELS = ("fixed_masked", "code31", "math31", "legacy_teacher", *fit.ARMS)
PANELS = ("source", "prior_anchored", "blind_anchored", "blind_free", "humaneval", "gsm8k")
BASELINES = {"fixed_masked": "fixed_masked", "code31": "code31", "math31": "math31"}


def path(role, panel):
    return REPORT / f"{role}_{panel}_native.json"


def freeze():
    if LOCK.exists():
        return study.leases.pinned(LOCK)
    source, unseen, old = design.freeze(), blind.freeze(), design.old.freeze()
    refs = (Path(__file__), Path(regression.__file__), design.LOCK, study.LOCK, blind.LOCK, design.old.LOCK,
            Path(source["source"]), Path(unseen["held"]), Path(old["held"]),
            OLD / "shared_teacher_role_frontier_candidate.json")
    settings = {"source": [source["source"], source["anchor_cap"]], "prior_anchored": [old["held"], old["anchored_cap"]],
                "blind_anchored": [unseen["held"], unseen["anchored_cap"]], "blind_free": [unseen["held"], unseen["free_cap"]]}
    spec = {"pins": {str(p): sha(p) for p in refs}, "settings": settings, "shapes": unseen["shapes"],
            "bootstrap_seed": 202612201356, "bootstrap_draws": 20000,
            "scope": "Freeze the new independent cases and primary statistics before any physical candidate is measured. "
                     "Independent author cases are the primary evaluation. The exposed prior independent wording is "
                     "reported as a reproducibility comparison. All admitted cached controls undergo identical native "
                     "evaluation. Both native batch shapes must execute the program and naturally finish to pass strict."}
    write_json(LOCK, spec)
    return spec


def open_spec(role):
    if role in BASELINES:
        return None, BASELINES[role]
    source = fit.candidate_path(role) if role in fit.ARMS else OLD / "shared_teacher_role_frontier_candidate.json"
    result = study.leases.pinned(source)
    if "model" not in result:
        raise ValueError(f"The frozen cached feasibility gate did not yield an actual {role} checkpoint")
    return source, result["model"]


def collect_panel(model, tok, panel, stops, spec):
    if panel == "gsm8k":
        rows, source = regression.generate_math(model, tok)
        return {"4": rows}, source
    if panel == "humaneval":
        rows, source = regression.generate_code(model, tok, stops)
        return {"archive": rows}, source
    casefile, cap = spec["settings"][panel]
    tasks = study.READ(Path(casefile))
    if panel == "blind_free":
        tasks = [q | {"question": q["free_prompt"], "input_ids": q["free_ids"]} for q in tasks]
    result = {}
    for shape in spec["shapes"]:
        rows, _, _ = design.old.earlier.guard.generate(model, tok, tasks, {"batch": shape, "cap": cap}, stops)
        result[str(shape)] = rows
        print(panel, shape, sum(q["correct"] for q in rows), sum(q["strict"] for q in rows), flush=True)
    return result, Path(casefile)


@torch.inference_mode()
def run(role, panels, gpu):
    spec, plan = freeze(), study.freeze()
    source, model_spec = open_spec(role)
    model_role = model_spec if source is None else role
    if source is not None:
        plan = plan | {"models": plan["models"] | {role: model_spec}}
    todo = []
    for panel in panels:
        out = path(role, panel)
        if out.exists():
            study.leases.pinned(out)
        else:
            todo.append((panel, out))
    if not todo:
        return
    refs = [LOCK, study.LOCK]
    if source is not None:
        refs.append(source)
    with study.leases.gpu_lease(gpu) as device:
        torch.use_deterministic_algorithms(True)
        torch.set_float32_matmul_precision("highest")
        model, tok = study.open_role(plan, model_role, device)
        for panel, out in todo:
            result, cases = collect_panel(model, tok, panel, plan["stops"], spec)
            evidence = {"pins": {str(p): sha(p) for p in (*refs, cases)}, "role": role, "panel": panel,
                        "gpu": gpu, "results": result}
            write_json(out, evidence)
            print(role, panel, [(k, len(v), sum(r["correct"] for r in v), sum(r["strict"] for r in v))
                                 for k, v in result.items()], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=("freeze", *MODELS))
    parser.add_argument("panels", nargs="*", choices=PANELS)
    parser.add_argument("--gpu", type=int, default=7)
    args = parser.parse_args()
    if args.role == "freeze":
        print(freeze()["settings"], flush=True)
    else:
        run(args.role, args.panels, args.gpu)
