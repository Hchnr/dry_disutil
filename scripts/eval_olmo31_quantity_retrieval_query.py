"""Cold-load static retrieval maps and score native programs and whole numerical replies."""

import argparse
from pathlib import Path

import numpy as np
import torch

from drydistill.olmo_rope import olmo_layer_rope
from scripts import eval_olmo31_order_role_regression as utility
from scripts import fit_olmo31_quantity_retrieval_query as fit
from scripts import olmo31_quantity_retrieval_cases as design
from scripts.ifeval_run import sha, verify, write_json

REPORT = design.REPORT
LOCK = REPORT / "evaluation_protocol.json"
ROLES = (*design.MODELS, *fit.ARMS)
READ = design.previous.data.read


def freeze():
    if LOCK.exists():
        plan = READ(LOCK)
        for path,digest in plan["pins"].items():
            verify(Path(path), digest)
        return plan
    settings = design.freeze()
    candidate_paths = [REPORT / f"{role}_candidate.json" for role in fit.ARMS]
    refs = (Path(__file__), design.LOCK, fit.LOCK, fit.DECISION, *candidate_paths)
    specs = {role: READ(path)["model"] for role,path in zip(fit.ARMS, candidate_paths, strict=True)}
    plan = {"pins": {str(q): sha(q) for q in refs}, "models": settings["models"] | specs,
            "batch": settings["batch"], "cap": settings["cap"], "stops": settings["stops"],
            "policy": "Greedy BF16 from the whole original prompt with no assistance or stop replacement. "
                      "Strict means the exact requested number and an actual natural EOS. Compare all three "
                      "original physical models, the learned teacher/head map, receiver-only, and equal "
                      "dose opposite map. Holdout includes entirely new named fields, two-digit quantities, "
                      "reordered fields, and branch-specific wording. Freeze all checkpoint and script "
                      "receipts before reading held outputs. Existing HumanEval and official GSM8K are "
                      "measured for the main map only as fixed regression, not candidate selection."}
    write_json(LOCK, plan)
    return plan


def single_record(source, raw):
    return raw | {k: source[k] for k in ("pair", "family", "role", "gold", "foil", "target_id")} | {
        "first_correct": bool(raw["tokens"] and raw["tokens"][0] == source["target_id"])
    }


def synth(net, tok, plan, panel):
    settings = design.freeze()
    cases = design.load_cases(settings, panel)
    outcome = []
    with olmo_layer_rope(net):
        for start in range(0, len(cases), plan["batch"]):
            rows = cases[start:start + plan["batch"]]
            raw = design.previous.TRIAL.run_batch(net, tok, rows, plan)
            outcome.extend(single_record(q, r) for q, r in zip(rows, raw, strict=True))
    return outcome, Path(settings["cases"][panel]["file"])


@torch.inference_mode()
def run(role, panels, gpu):
    plan = freeze()
    all_pending = []
    for label in panels:
        out = REPORT / f"{role}_{label}_cold.json"
        if out.exists():
            previous = READ(out)
            for key,digest in previous["pins"].items():
                verify(Path(key), digest)
        else:
            all_pending.append((label, out))
    if not all_pending:
        return
    native = design.previous.BASE.models
    with native.leases.gpu_lease(gpu) as device:
        torch.use_deterministic_algorithms(True)
        torch.set_float32_matmul_precision("highest")
        net, tok = native.open_role(plan, role, device)
        for panel, out in all_pending:
            if panel == "gsm8k":
                rows, ref = utility.generate_math(net, tok)
            elif panel == "humaneval":
                rows, ref = utility.generate_code(net, tok, plan["stops"])
            else:
                rows, ref = synth(net, tok, plan, panel)
            pins = {str(path): sha(path) for path in (LOCK, Path(__file__), ref)}
            result = {"pins": pins, "role": role, "panel": panel, "gpu": gpu, "rows": rows,
                      "strict": sum(r["strict"] for r in rows), "correct": sum(r["correct"] for r in rows)}
            write_json(out, result)
            print(role, panel, len(rows), result["strict"], result["correct"], flush=True)


def count_group(rows):
    result = {}
    for key in design.previous.QUERIES:
        subset = [q for q in rows if q["role"] == key]
        result[key] = {k: sum(q[k] for q in subset) for k in ("first_correct", "correct", "strict")}
        result[key]["eos"] = sum(q["terminal"] is not None for q in subset)
        result[key]["foil"] = sum(q["answer"] == q["foil"] for q in subset)
    paired = design.pairs(rows)
    result["paired"] = sum(r["base"]["strict"] and r["net"]["strict"] for r in paired.values())
    result["all_three"] = sum(all(q["strict"] for q in by_role.values()) for by_role in paired.values())
    return result


def paired_delta(base, other):
    if [r["id"] for r in base] != [r["id"] for r in other]:
        raise ValueError("Pairing does not cover identical prompts in frozen order")
    families = sorted({q["family"] for q in base})
    by_family = np.array([np.mean([int(y["strict"]) - int(x["strict"]) for x,y in zip(base, other, strict=True)
                                  if x["family"] == family and x["role"] in design.BASE_ROLE])
                          for family in families])
    draws = np.random.default_rng(3812601).integers(0, len(families), size=(20000, len(families)))
    result = {"mean_pp": float(by_family.mean() * 100), "95pct_interval_pp":
              (np.quantile(by_family[draws].mean(axis=1), [.025,.975]) * 100).tolist()}
    for flag in ("first_correct", "correct", "strict"):
        gain = [y["id"] for x,y in zip(base,other,strict=True) if y[flag] and not x[flag]]
        loss = [x["id"] for x,y in zip(base,other,strict=True) if x[flag] and not y[flag]]
        result[flag] = {"gains": gain, "losses": loss}
    return result


def summarize():
    refs = [LOCK]
    outcome = {}
    for panel in ("source", "held"):
        paths = {role: REPORT / f"{role}_{panel}_cold.json" for role in ROLES}
        loaded = {k: READ(v)["rows"] for k,v in paths.items() if v.exists()}
        if "fixed_masked" not in loaded:
            continue
        refs.extend(paths[k] for k in loaded)
        outcome[panel] = {"counts": {k: count_group(r) for k,r in loaded.items()},
                          "delta_from_fixed": {k: paired_delta(loaded["fixed_masked"], r)
                                               for k,r in loaded.items() if k != "fixed_masked"}}
    for panel in ("gsm8k", "humaneval"):
        path = REPORT / f"teacher_retrieval_{panel}_cold.json"
        if path.exists():
            row = READ(path)
            refs.append(path)
            outcome[panel] = {k: row[k] for k in ("correct","strict")}
    result = {"pins": {str(path): sha(path) for path in refs}, "panels": outcome}
    write_json(REPORT / "paired.json", result)
    for label, values in outcome.items():
        print(label, values.get("counts", values), flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("freeze", "run", "report"))
    parser.add_argument("--gpu", type=int, choices=(3, 4))
    parser.add_argument("--role", choices=ROLES)
    parser.add_argument("--panels", nargs="+", choices=("source","held","gsm8k","humaneval"), default=("source","held"))
    args = parser.parse_args()
    if args.step == "freeze":
        freeze()
    elif args.step == "run":
        if args.gpu is None or args.role is None:
            parser.error("run requires role and GPU")
        run(args.role, args.panels, args.gpu)
    else:
        summarize()
