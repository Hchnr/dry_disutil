"""Independently reload the fallback model and score the frozen blind author cohort."""

import argparse
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import torch

from scripts import fit_olmo3_fallback_memory as physical
from scripts import retry_olmo3_fallback_native_fit as retry
from scripts.ifeval_run import sha, verify, write_json

study, prior = physical.study, physical.prior
COLD = study.receipt("cold_protocol")
FREE = study.receipt("cold_paired")
BLIND = study.receipt("blind_paired")
REGISTRATION = study.receipt("blind_protocol")


def freeze():
    if COLD.exists():
        return prior.pinned(COLD)
    fit = prior.pinned(physical.FIT)
    if not fit["published"]:
        raise ValueError("No same-parameter native candidate passed the training fit")
    parent = study.predecessor
    guards = (parent.REPORT / "physical_free_raw.json", parent.REPORT / "blind_native_causal.json",
              parent.CAL, parent.previous.CAL, parent.previous.HOLD, parent.parent.SUPPLEMENT,
              study.validation.CASES)
    selection = (retry.SELECTION,) if retry.SELECTION.exists() else ()
    refs = (Path(__file__), study.LOCK, study.receipt("student"), physical.LOCK, physical.FIT, physical.MODEL,
            *selection, *guards)
    model = prior.READ(physical.MODEL)
    if model["parameters"] != study.freeze()["model"]["parameters"]:
        raise ValueError("Native parameter budget changed")
    plan = {"pins": {str(p): sha(p) for p in refs}, "model": model, "gpu": 4,
            "scope": "Free B4 and B1 on the original train tracks and old disclosures. All used source repairs need "
                     "real EOS and correct function execution, old strict successes cannot be lost. Exactness is "
                     "measured independently from functional retention. Older held results only score regression; "
                     "the training optimizer did not load them."}
    write_json(COLD, plan)
    return plan


def comparisons(cases, original, observed):
    by_shape = {}
    for shape in ("4", "1"):
        if any(q["id"] != a["id"] or q["id"] != b["id"]
               for q, a, b in zip(cases, original[shape], observed[shape], strict=True)):
            raise ValueError("Cold case order changed")
        ab = list(zip(original[shape], observed[shape], strict=True))
        by_shape[shape] = {"strict": [sum(r["strict"] for r in x[shape]) for x in (original, observed)],
                           "eos": [sum(r["finish"] == "eos" for r in x[shape]) for x in (original, observed)],
                           "gains": [b["id"] for a, b in ab if b["strict"] and not a["strict"]],
                           "losses": [a["id"] for a, b in ab if a["strict"] and not b["strict"]],
                           "exact_on_previously_strict": sum(a["strict"] and study.driver.words(a) == study.driver.words(b)
                                                             for a, b in ab),
                           "exact": sum(study.driver.words(a) == study.driver.words(b) for a, b in ab)}
    return by_shape


@torch.inference_mode()
def cold_shard(gpu=None, names=None):
    plan = freeze()
    base = study.freeze()
    packs = {name: data for name, *data in physical.collections(True)}
    if names and not set(names) <= packs.keys():
        raise ValueError("Unknown cold replay cohort")
    pending = [name for name in packs if (not names or name in names) and not study.receipt(f"cold_{name}").exists()]
    if not pending:
        return []
    selected_gpu = plan["gpu"] if gpu is None else gpu
    with prior.gpu_lease(selected_gpu) as device:
        torch.set_float32_matmul_precision("highest")
        net, tok = prior.model({"models": {physical.ROLE: plan["model"]}}, physical.ROLE, device)
        for name in pending:
            cases, baseline, cap = packs[name]
            traces = {str(shape): prior.OLD.generate(net, tok, cases, base | {"cap": cap, "batch": shape})
                      for shape in (4, 1)}
            observed = comparisons(cases, baseline, traces)
            study.store(f"cold_{name}", {"actual_gpu": selected_gpu, "results": traces}, (COLD, physical.MODEL))
            compact = {s: (x["strict"], len(x["gains"]), len(x["losses"])) for s, x in observed.items()}
            print("cold fallback", name, compact, flush=True)
    return pending


def collect():
    if FREE.exists():
        return prior.pinned(FREE)
    freeze()
    results, brief, locations = {}, {}, {}
    packs = physical.collections(True)
    for name, cases, baseline, _ in packs:
        shard = study.saved(f"cold_{name}")
        results[name], locations[name] = shard["results"], shard["actual_gpu"]
        brief[name] = comparisons(cases, baseline, results[name])
    repaired = set.intersection(*(set(x["gains"]) for x in brief["new_training"].values()))
    required = set(prior.pinned(physical.LOCK)["anchors"])
    no_lost = not any(item["losses"] for cohort in brief.values() for item in cohort.values())
    ok = required.issubset(repaired) and no_lost
    study.store("cold_raw", results, (COLD, physical.MODEL, *(study.receipt(f"cold_{p[0]}") for p in packs)))
    data = {"pins": {str(p): sha(p) for p in (COLD, study.receipt("cold_raw"))},
            "required": sorted(required), "dual_repaired": sorted(repaired), "qualified": ok,
            "groups": brief, "actual_gpus": locations}
    write_json(FREE, data)
    return data


def cold(gpu=None):
    cold_shard(gpu)
    return collect()


def register():
    if REGISTRATION.exists():
        return prior.pinned(REGISTRATION)
    report = prior.pinned(FREE)
    if not report["qualified"]:
        raise ValueError("Unqualified physical replay cannot enter frozen blind scoring")
    data = study.freeze()
    pins = (Path(__file__), study.LOCK, physical.MODEL, FREE, COLD)
    registry = {"pins": {str(p): sha(p) for p in pins},
                "roles": {"baseline": data["model"], "candidate": prior.READ(physical.MODEL)},
                "cap": data["cap"], "stops": data["stops"], "held_sha256": data["held_sha256"], "gpu": 3,
                "scope": "Strict independent future author cohort, true B1 and B4 and EOS. Same GPU, exact rosters. "
                         "No fit, model or threshold choice from either held arm."}
    write_json(REGISTRATION, registry)
    return registry


@torch.inference_mode()
def evaluate(gpu=None):
    if BLIND.exists():
        return prior.pinned(BLIND)
    plan = register()
    verify(study.HELD, plan["held_sha256"])
    cases = prior.READ(study.HELD)
    values = {}
    with prior.gpu_lease(plan["gpu"] if gpu is None else gpu) as device:
        torch.set_float32_matmul_precision("highest")
        for role in plan["roles"]:
            tag = f"blind_{role}"
            if study.receipt(tag).exists():
                values[role] = study.saved(tag)
                continue
            net, tok = prior.model({"models": plan["roles"]}, role, device)
            measured = {str(shape): prior.OLD.generate(net, tok, cases, plan | {"batch": shape})
                        for shape in (4, 1)}
            values[role] = measured
            study.store(tag, measured, (REGISTRATION,))
            del net
            torch.cuda.empty_cache()
    canonical = [{"recovery": "reentry", "state": "reentry", "neutral": "neutral"}[r["mode"]] for r in cases]
    labeled = [q | {"mode": mode} for q, mode in zip(cases, canonical, strict=True)]
    pairs = study.predecessor.parent.compare(
        {"author": labeled}, *({"author": values[arm]} for arm in ("baseline", "candidate")))
    deps = (REGISTRATION, study.receipt("blind_baseline"), study.receipt("blind_candidate"))
    result = {"pins": {str(p): sha(p) for p in deps}, "paired": pairs}
    write_json(BLIND, result)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("prepare", "cold", "cold-shard", "collect", "blind"))
    p.add_argument("--gpu", type=int)
    p.add_argument("--cohort", action="append")
    args = p.parse_args()
    funcs = {"prepare": freeze, "cold": lambda: cold(args.gpu),
             "cold-shard": lambda: cold_shard(args.gpu, args.cohort),
             "collect": collect, "blind": lambda: evaluate(args.gpu)}
    selected = prior.pinned(retry.SELECTION)["qualifier"] if retry.SELECTION.exists() else None
    if retry.SELECTION.exists() and selected is None:
        raise ValueError("No source-only candidate passed the physical bounded fit")
    with patch.multiple(physical, **retry.paths(selected)) if selected else nullcontext():
        print(funcs[args.stage](), flush=True)
