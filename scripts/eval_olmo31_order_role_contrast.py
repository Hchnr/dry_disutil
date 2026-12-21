"""Cold evaluation of anchored and open-body order-role programs."""

import argparse
from pathlib import Path

import torch

from scripts import fit_olmo31_order_role_contrast as fit
from scripts.ifeval_run import sha, write_json

design, study, REPORT = fit.design, fit.study, fit.REPORT
guard = design.earlier.guard
PANELS = ("source_anchored", "held_anchored", "held_free")
LOCK = REPORT / "evaluation_protocol.json"


def freeze():
    if LOCK.exists():
        return study.leases.pinned(LOCK)
    plan = design.freeze()
    refs = (Path(__file__), design.LOCK, fit.LOCK, study.LOCK)
    result = {"pins": {str(p): sha(p) for p in refs}, "source": plan["source"], "held": plan["held"],
              "anchored_cap": plan["anchored_cap"], "free_cap": plan["free_cap"], "shapes": [1, 4],
              "seed": 202612201315, "draws": 20000,
              "scope": "Load the actual BF16 candidate cold. Held decoding requires strict source execution "
                       "gains without source strict pass loss in either B1 or B4. Whole-body held prompts "
                       "use the first pre-frozen held wording per family and mode."}
    write_json(LOCK, result)
    return result


def path(role, panel):
    return REPORT / f"{role}_{panel}.json"


def cold_admission(role):
    before = study.leases.pinned(path("fixed_masked", "source_anchored"))["results"]
    after = study.leases.pinned(path(role, "source_anchored"))["results"]
    evidence = {}
    for shape in ("1", "4"):
        base, new = before[shape], after[shape]
        if [q["id"] for q in base] != [q["id"] for q in new]:
            raise ValueError("Source cold identities differ")
        evidence[shape] = {"reference": sum(q["strict"] for q in base), "candidate": sum(q["strict"] for q in new),
                           "gains": [v["id"] for v, u in zip(new, base, strict=True) if v["strict"] and not u["strict"]],
                           "losses": [u["id"] for v, u in zip(new, base, strict=True) if u["strict"] and not v["strict"]]}
    admitted = all(row["gains"] and not row["losses"] for row in evidence.values())
    refs = (LOCK, path("fixed_masked", "source_anchored"), path(role, "source_anchored"))
    result = {"pins": {str(p): sha(p) for p in refs}, "role": role, "admitted": admitted, "source": evidence}
    target = REPORT / f"{role}_cold_admission.json"
    write_json(target, result)
    return target, result


def load_config(role, panel):
    plans = study.freeze()
    refs = [LOCK, study.LOCK]
    if role in fit.ARMS:
        candidate_path = REPORT / f"{role}_candidate.json"
        candidate = study.leases.pinned(candidate_path)
        if not candidate["cold_eligible"]:
            raise ValueError("Physical edit missed the frozen cached source or guard criterion")
        if panel != "source_anchored":
            cold, tests = cold_admission(role)
            if not tests["admitted"]:
                raise ValueError(f"{role} did not pass the frozen native cold source test")
            refs.append(cold)
        plans = plans | {"models": plans["models"] | {role: candidate["model"]}}
        refs.append(candidate_path)
    return plans, refs


@torch.inference_mode()
def run(role, panel, gpu):
    config = freeze()
    destination = path(role, panel)
    if destination.exists():
        return study.leases.pinned(destination)
    plans, refs = load_config(role, panel)
    subset = "source" if panel == "source_anchored" else "held"
    casefile = Path(config[subset])
    tasks = study.READ(casefile)
    refs.append(casefile)
    if panel == "held_free":
        tasks = [q | {"question": q["free_prompt"], "input_ids": q["free_ids"]} for q in tasks if q["style"] == 0]
    cap = config["free_cap"] if panel == "held_free" else config["anchored_cap"]
    results = {}
    with study.leases.gpu_lease(gpu) as device:
        torch.use_deterministic_algorithms(True)
        torch.set_float32_matmul_precision("highest")
        model, tok = study.open_role(plans, role, device)
        for shape in config["shapes"]:
            rows, _, _ = guard.generate(model, tok, tasks, {"cap": cap, "batch": shape}, plans["stops"])
            results[str(shape)] = rows
            print(role, panel, shape, sum(q["correct"] for q in rows), sum(q["strict"] for q in rows), flush=True)
    scored = {"pins": {str(p): sha(p) for p in refs}, "role": role, "gpu": gpu, "panel": panel,
              "cap": cap, "results": results}
    write_json(destination, scored)
    return scored


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=("freeze", *design.MODELS, *fit.ARMS))
    parser.add_argument("panels", nargs="*", choices=PANELS, default=["source_anchored"])
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()
    if args.role == "freeze":
        freeze()
    else:
        for panel in args.panels:
            run(args.role, panel, args.gpu)
