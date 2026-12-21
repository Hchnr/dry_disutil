"""Measure physical early-branch protection on the original and new code panels."""

import argparse
from pathlib import Path

import numpy as np
import torch

from drydistill import generation
from drydistill.olmo_rope import olmo_layer_rope
from scripts import eval_olmo31_sorting_readout_metric as prior
from scripts import fit_olmo31_sorting_onset_guard as fit
from scripts.ifeval_run import sha, write_json


source, report = fit.capture, fit.REPORT
suite, study, guard = source.suite, source.study, source.guard
COLD = report / "cold.json"
LOCK = report / "evaluation_protocol.json"
ROLES = (fit.ROLE, "fixed_masked", prior.fitted.ROLE, prior.fitted.previous.ROLE)


def plans():
    prior_plan = prior.models()
    proof = study.leases.pinned(fit.OUT)
    if not proof["eligible_for_cold"]:
        raise ValueError("Early guard has no candidate for cold re-evaluation")
    return prior_plan | {"models": prior_plan["models"] | {fit.ROLE: proof["model"]}}


def cold(gpu):
    if COLD.exists():
        return study.leases.pinned(COLD)
    model_plan = plans()
    frozen = source.freeze()
    parent = study.leases.pinned(source.OUT)
    cases = study.READ(Path(frozen["partitions"]["fit"]["path"]))
    archived = suite.freeze()
    program = study.READ(Path(archived["source"]))
    previous = study.leases.pinned(prior.COLD)["source"]
    ordinary = study.leases.pinned(prior.control.COLD)
    runs, generated = {}, []
    with study.leases.gpu_lease(gpu) as device:
        torch.use_deterministic_algorithms(True)
        torch.set_float32_matmul_precision("highest")
        model, tok = study.open_role(model_plan, fit.ROLE, device)
        with olmo_layer_rope(model):
            for i in range(0, len(cases), frozen["batch"]):
                captured = source.batch(model, cases[i:i+frozen["batch"]], frozen, model_plan["stops"])
                generated.extend({"id": name, "tokens": tokens} for name, tokens, _ in captured)
        for shape in archived["batch"]:
            raw, _, _ = guard.generate(model, tok, program, archived | {"batch": shape}, model_plan["stops"])
            items = {r["id"]: r for r in raw}
            key = str(shape)
            expected = ordinary["source"][key]["source_targets"]
            count = sum(items[q]["strict"] for q in expected)
            runs[key] = {"rows": raw, "strict": sum(q["strict"] for q in raw),
                         "targets_retained": count, "matches_previous": prior.equal(raw, previous[key]["rows"])}
            print("onset cold source", shape, runs[key]["strict"], "retained", count, flush=True)
    if [q["id"] for q in generated] != [q["id"] for q in parent["tracks"]]:
        raise ValueError("Onset source identities changed")
    exact = {a["id"]: a["tokens"] == b["tokens"] for a,b in zip(generated, parent["tracks"], strict=True)}
    kept = {"pins": {str(p): sha(p) for p in (Path(__file__), source.LOCK, source.OUT, fit.OUT, prior.COLD, prior.control.COLD)},
            "gpu": gpu, "exact_onset": exact, "onset": generated, "source": runs,
            "admitted": all(r["targets_retained"] >= 6 for r in runs.values())}
    write_json(COLD, kept)
    print("onset cold", sum(exact.values()), "/", len(exact), flush=True)
    return kept


def freeze():
    if LOCK.exists():
        return study.leases.pinned(LOCK)
    frozen, reference = source.freeze(), prior.evaluation_protocol()
    detail = study.leases.pinned(COLD)
    refs = Path(__file__), COLD, fit.OUT, source.LOCK, prior.LOCK
    rule = {"pins": {str(p): sha(p) for p in refs}, "admitted": detail["admitted"], "sort": reference["sort"],
            "broad": frozen["partitions"]["held"]["path"], "human": reference["human"],
            "scope": "Compare onset guard and the two previously frozen equal-budget FFN updates. Use a "
                     "second disjoint fixed-hash MBPP author-test panel for code breadth. Previously evaluated "
                     "HumanEval and the recent sorting panel are regression checks, not new tests."}
    write_json(LOCK, rule)
    return rule


def evaluate(gpu, role, panel):
    rule, plan = freeze(), plans()
    path = report / f"{role}_{panel}.json"
    if path.exists():
        return study.leases.pinned(path)
    if panel == "sort" and not rule["admitted"]:
        raise ValueError("The recent sorting panel requires native source qualification")
    compared = {}
    with study.leases.gpu_lease(gpu) as device:
        torch.use_deterministic_algorithms(True)
        torch.set_float32_matmul_precision("highest")
        net, tok = study.open_role(plan, role, device)
        if panel == "sort":
            settings = suite.freeze()
            cases = study.READ(Path(rule["sort"]))
            for b in settings["batch"]:
                compared[str(b)], _, _ = guard.generate(net, tok, cases, settings | {"batch": b}, plan["stops"])
                print(role, panel, b, flush=True)
        elif panel == "math":
            original = prior.math_eval.freeze()
            compared["whole"] = []
            with prior.math_eval.MARGIN.guarded.olmo_layer_rope(net):
                for i in range(0, len(original["cases"]), original["batch"]):
                    tasks = original["cases"][i:i+original["batch"]]
                    vals = prior.math_eval.BASE.prior.TRIAL.run_batch(net, tok, tasks, original)
                    compared["whole"].extend(q | prior.math_eval.BASE.prior.brief(q) for q in vals)
                    print(role, panel, len(compared["whole"]), flush=True)
        else:
            if panel == "human":
                settings, cases = rule["human"], generation.load_rows("humaneval")
                if [q["id"] for q in cases] != settings["ids"]:
                    raise ValueError("Held HumanEval regression changed ID order")
                cases = [q | {"category":"code", "input_ids":tok.encode(q["question"], add_special_tokens=False).ids}
                         for q in cases]
            else:
                settings, cases = guard.freeze(), study.READ(Path(rule["broad"]))
            compared["whole"], _, _ = guard.generate(net, tok, cases, settings, plan["stops"])
            print(role, panel, sum(a["correct"] for a in compared["whole"]), "/", len(cases), flush=True)
    refs = (LOCK, prior.math_eval.LOCK) if panel == "math" else (LOCK,)
    result = {"pins": {str(p): sha(p) for p in refs}, "role": role, "panel": panel, "rows": compared, "gpu": gpu}
    write_json(path, result)
    return result


def summarize():
    rule = freeze()
    evidence, refs = {}, [Path(__file__), LOCK]
    rng = np.random.default_rng(2026122032)
    for panel in ("broad", "human", "math", "sort"):
        new = report / f"{fit.ROLE}_{panel}.json"
        if not new.exists():
            continue
        refs.append(new)
        current = study.leases.pinned(new)["rows"]
        if panel == "sort":
            prior_paths = [prior.REPORT / f"{k}_sort.json" for k in ("fixed_masked", prior.fitted.previous.ROLE, prior.fitted.ROLE)]
            refs.extend(prior_paths)
            all_roles = [study.leases.pinned(x)["rows"] for x in prior_paths] + [current]
            groups = study.READ(Path(rule["sort"]))
            families = sorted({q["family"] for q in groups})
            totals = {}
            for key, row in zip(("fixed_masked", prior.fitted.previous.ROLE, prior.fitted.ROLE, fit.ROLE), all_roles, strict=True):
                win = [a["strict"] and b["strict"] for a, b in zip(row["1"],row["4"],strict=True)]
                totals[key] = [r["id"] for r, w in zip(row["1"],win,strict=True) if w]
            samples = rng.integers(len(families), size=(20000,len(families)))
            effects = {}
            for arm in ("fixed_masked", prior.fitted.previous.ROLE, prior.fitted.ROLE):
                y = {k: np.asarray([np.mean([q["id"] in totals[k] for q in groups if q["family"]==family])
                                      for family in families]) for k in (arm, fit.ROLE)}
                difference = y[fit.ROLE] - y[arm]
                effects[arm] = {"delta_pp": float(100*difference.mean()),
                                "ci95_pp": (100*np.quantile(difference[samples].mean(1),[.025,.975])).tolist()}
            evidence[panel] = {"strict_both":totals, "paired":effects, "n":len(groups)}
            continue
        metric = "strict" if panel=="math" else "correct"
        if panel == "broad":
            paths = {r:report / f"{r}_broad.json" for r in ("fixed_masked", prior.fitted.ROLE)}
        elif panel == "human":
            paths = {"fixed_masked":study.REPORT/"fixed_masked_humaneval_guard.json",
                     prior.fitted.ROLE:prior.REPORT/f"{prior.fitted.ROLE}_human.json",
                     prior.fitted.previous.ROLE:prior.control.REPORT/f"{prior.fitted.previous.ROLE}_human.json"}
        else:
            paths = {"fixed_masked":prior.math_eval.REPORT/"fixed_masked.json",
                     prior.fitted.ROLE:prior.REPORT/f"{prior.fitted.ROLE}_math.json"}
        samples = rng.integers(len(current["whole"]), size=(20000,len(current["whole"])))
        evidence[panel] = {"n":len(current["whole"]), "strict":sum(r["strict"] for r in current["whole"]), "comparison":{}}
        for role, baseline in paths.items():
            refs.append(baseline)
            d = study.READ(baseline)["rows"]
            rows = d["whole"] if isinstance(d,dict) else d
            evidence[panel]["comparison"][role] = prior.paired(current["whole"], rows, metric, samples)
    result = {"pins": {str(p): sha(p) for p in refs}, "panels":evidence}
    write_json(report / "paired.json", result)
    print(evidence, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", choices=("cold","freeze","sort","human","broad","math","summarize"))
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--role", choices=ROLES, default=fit.ROLE)
    args = parser.parse_args()
    if args.panel == "cold":
        cold(args.gpu)
    elif args.panel == "freeze":
        print(freeze()["admitted"], flush=True)
    elif args.panel == "summarize":
        summarize()
    else:
        evaluate(args.gpu, args.role, args.panel)
