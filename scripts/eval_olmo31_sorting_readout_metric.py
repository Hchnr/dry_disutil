"""Cold-check the protected metric and compare held programs with equal-budget baselines."""

import argparse
from pathlib import Path

import numpy as np
import torch

from drydistill import generation
from scripts import eval_olmo31_layer_arithmetic_attention_blind as math_eval
from scripts import eval_olmo31_sorting_ffn_margins as control
from scripts import fit_olmo31_sorting_readout_metric as fitted
from scripts.ifeval_run import sha, verify, write_json


protocol, source, study = fitted.protocol, fitted.source, fitted.study
suite, guard = protocol.suite, protocol.guard
REPORT = fitted.REPORT
COLD, LOCK, SUMMARY = REPORT / "cold.json", REPORT / "evaluation_protocol.json", REPORT / "paired.json"
ROLES = (fitted.ROLE, fitted.previous.ROLE, "fixed_masked", "math31", "code31")


def models():
    prior = control.models()
    receipt = study.leases.pinned(fitted.OUT)
    if not receipt["eligible_for_cold"]:
        raise ValueError("The protected fit did not reproduce its source actions")
    return prior | {"models": prior["models"] | {fitted.ROLE: receipt["model"]}}


def equal(a, b):
    if [r["id"] for r in a] != [r["id"] for r in b]:
        raise ValueError("Different task identities in paired pass")
    return sum(x["tokens"] == y["tokens"] and x["natural_eos"] == y["natural_eos"]
               for x, y in zip(a, b, strict=True))


def cold(gpu):
    if COLD.exists():
        return study.leases.pinned(COLD)
    plans, source_cases = models(), suite.freeze()
    old = study.leases.pinned(control.COLD)
    neutral_input = guard.cases(guard.freeze(), "fit")
    neutral_receipt = guard.REPORT / "fit_activations.json"
    neutral_old = study.leases.pinned(neutral_receipt)["rows"]
    cases = study.READ(Path(source_cases["source"]))
    trace = {}
    with study.leases.gpu_lease(gpu) as device:
        torch.use_deterministic_algorithms(True)
        torch.set_float32_matmul_precision("highest")
        model, tok = study.open_role(plans, fitted.ROLE, device)
        for shape in source_cases["batch"]:
            native, _, _ = guard.generate(model, tok, cases, source_cases | {"batch": shape}, plans["stops"])
            prior = old["source"][str(shape)]["programs"]
            as_map = {r["id"]: r for r in native}
            witness = old["source"][str(shape)]["source_targets"]
            retained = sum(as_map[r]["strict"] for r, flags in witness.items() if flags["strict"])
            strict_loss = [b["id"] for a, b in zip(native, prior, strict=True) if b["strict"] and not a["strict"]]
            trace[str(shape)] = {"rows": native, "exact": equal(native, prior), "retained_source": retained,
                                 "strict": sum(q["strict"] for q in native), "lost_vs_ordinary": strict_loss}
        neutral, _, _ = guard.generate(model, tok, neutral_input, guard.freeze(), plans["stops"])
    exact = equal(neutral, neutral_old)
    losses = [b["id"] for a, b in zip(neutral, neutral_old, strict=True) if b["correct"] and not a["correct"]]
    c = {"pins": {str(p): sha(p) for p in (Path(__file__), fitted.OUT, protocol.LOCK, control.COLD, neutral_receipt)},
         "source": trace, "neutral": neutral, "neutral_exact": exact, "neutral_function_losses": losses,
         "admitted": all(t["retained_source"] >= 6 for t in trace.values()) and not losses, "gpu": gpu}
    write_json(COLD, c)
    print("protected cold", {k: {q: x for q, x in v.items() if q != "rows"} for k, v in trace.items()},
          "neutral exact", exact, "eligible", c["admitted"], flush=True)
    return c


def evaluation_protocol():
    if LOCK.exists():
        return study.leases.pinned(LOCK)
    guard_receipt, set_protocol = study.leases.pinned(COLD), protocol.freeze()
    human_ref = study.REPORT / "humaneval_guard_protocol.json"
    human = study.leases.pinned(human_ref)
    d = {"pins": {str(p): sha(p) for p in (Path(__file__), COLD, fitted.OUT, protocol.LOCK, human_ref, math_eval.LOCK)},
         "sort": set_protocol["sorting"], "broad": set_protocol["mbpp"],
         "human": {"batch": human["batch"], "cap": human["cap"], "ids": human["case_ids"]},
         "draws": 20000, "seed": 20121591, "admitted": guard_receipt["admitted"],
         "scope": "The same native evaluator at the real parameter budget for fixed fusion, ordinary-margin "
                  "update and protected-readout update. New authored sorting families, new selection of "
                  "official MBPP test IDs and unchanged HumanEval and historical held math regressions."}
    write_json(LOCK, d)
    return d


def evaluate(role, panel, gpu):
    frozen, plan = evaluation_protocol(), models()
    if panel == "sort" and not frozen["admitted"]:
        raise ValueError("Independent program evaluation needs the native source qualification")
    out = REPORT / f"{role}_{panel}.json"
    if out.exists():
        return study.leases.pinned(out)
    math = math_eval.freeze() if panel == "math" else None
    rows = {}
    with study.leases.gpu_lease(gpu) as device:
        torch.use_deterministic_algorithms(True)
        torch.set_float32_matmul_precision("highest")
        model, tok = study.open_role(plan, role, device)
        if panel == "sort":
            cases, settings = study.READ(Path(frozen["sort"])), suite.freeze()
            for b in settings["batch"]:
                rows[str(b)], _, _ = guard.generate(model, tok, cases, settings | {"batch": b}, plan["stops"])
                print(role, panel, b, sum(r["strict"] for r in rows[str(b)]), flush=True)
        elif panel == "math":
            rows["whole"] = []
            with math_eval.MARGIN.guarded.olmo_layer_rope(model):
                for start in range(0, len(math["cases"]), math["batch"]):
                    block = math["cases"][start:start + math["batch"]]
                    results = math_eval.BASE.prior.TRIAL.run_batch(model, tok, block, math)
                    rows["whole"].extend(q | math_eval.BASE.prior.brief(q) for q in results)
                    print(role, panel, len(rows["whole"]), flush=True)
        else:
            if panel == "human":
                settings = frozen["human"]
                cases = generation.load_rows("humaneval")
                if [q["id"] for q in cases] != settings["ids"]:
                    raise ValueError("HumanEval regression identities changed")
                cases = [q | {"category": "code", "input_ids": tok.encode(q["question"], add_special_tokens=False).ids}
                         for q in cases]
            else:
                settings, cases = guard.freeze(), study.READ(Path(frozen["broad"]))
            rows["whole"], _, _ = guard.generate(model, tok, cases, settings, plan["stops"])
            print(role, panel, sum(q["correct"] for q in rows["whole"]), flush=True)
    refs = (Path(__file__), LOCK, math_eval.LOCK) if math is not None else (Path(__file__), LOCK)
    receipt = {"pins": {str(p): sha(p) for p in refs}, "role": role, "panel": panel, "rows": rows, "gpu": gpu}
    write_json(out, receipt)
    return receipt


def paired(new, old, metric, samples):
    if [r["id"] for r in new] != [r["id"] for r in old]:
        raise ValueError("Paired rows must match")
    diff = np.array([int(a[metric]) - int(b[metric]) for a, b in zip(new, old, strict=True)])
    return {"reference": sum(q[metric] for q in old), "candidate": sum(q[metric] for q in new),
            "gains": [q["id"] for q, d in zip(new, diff, strict=True) if d > 0],
            "losses": [q["id"] for q, d in zip(new, diff, strict=True) if d < 0],
            "delta_pp": float(100 * np.mean(diff)),
            "ci95_pp": (100 * np.quantile(diff[samples].mean(1), [.025, .975])).tolist()}


def summarize():
    plan = evaluation_protocol()
    rng = np.random.default_rng(plan["seed"])
    refs, panels = [Path(__file__), LOCK], {}

    def read(file):
        file = Path(file)
        refs.append(file)
        return study.leases.pinned(file) if "pins" in study.READ(file) else study.READ(file)

    if plan["admitted"]:
        cases = study.READ(Path(plan["sort"]))
        ids = [q["id"] for q in cases]
        families = sorted({q["family"] for q in cases})
        grouped, counts = {}, {}
        for role in ROLES:
            d = read(REPORT / f"{role}_sort.json")["rows"]
            if any([q["id"] for q in shape] != ids for shape in d.values()):
                raise ValueError("Wrong new authored case order")
            strict = [a["strict"] and b["strict"] for a, b in zip(d["1"], d["4"], strict=True)]
            grouped[role] = np.array([np.mean([win for q, win in zip(cases, strict) if q["family"] == f])
                                      for f in families])
            counts[role] = {mode: sum(w for q, w in zip(cases, strict) if q["mode"] == mode)
                            for mode in ("index", "visit")}
        draws = rng.integers(len(families), size=(plan["draws"], len(families)))
        y = grouped[fitted.ROLE]
        ci = {}
        for label in ("fixed_masked", fitted.previous.ROLE, "best_teacher"):
            candidates = [grouped["code31"], grouped["math31"]] if label == "best_teacher" else [grouped[label]]
            delta = 100 * (y[draws].mean(1) - np.maximum.reduce([x[draws].mean(1) for x in candidates]))
            ci[label] = {"delta_pp": float(100 * (y.mean() - max(x.mean() for x in candidates))),
                         "ci95_pp": np.quantile(delta, [.025, .975]).tolist()}
        panels["sort"] = {"n": len(ids), "both": counts, "paired": ci}
    for panel in ("broad", "human", "math"):
        candidate = REPORT / f"{fitted.ROLE}_{panel}.json"
        if not candidate.exists():
            continue
        learned = read(candidate)["rows"]["whole"]
        if panel == "human":
            refs_pair = (study.REPORT / "fixed_masked_humaneval_guard.json",
                         control.REPORT / f"{fitted.previous.ROLE}_human.json")
            controls = [read(refs_pair[0])["rows"], read(refs_pair[1])["rows"]["whole"]]
            stops = set(study.freeze()["stops"])
            controls[0] = [r | {"natural_eos": r["eos"]} for r in controls[0]]
            def trim(rows):
                return [r | {"tokens": r["tokens"][:-1] if r["tokens"] and r["tokens"][-1] in stops else r["tokens"]}
                        for r in rows]
            learned, controls[1] = trim(learned), trim(controls[1])
        elif panel == "math":
            receipt = math_eval.REPORT / "fixed_masked.json"
            verified = read(receipt)
            verify(math_eval.LOCK, verified["protocol_sha256"])
            controls = [verified["rows"]]
        else:
            controls = [read(REPORT / f"{r}_broad.json")["rows"]["whole"] for r in ("fixed_masked", fitted.previous.ROLE)]
        samples = rng.integers(len(learned), size=(plan["draws"], len(learned)))
        metric = "strict" if panel == "math" else "correct"
        panels[panel] = {"n": len(learned), "strict": sum(q["strict"] for q in learned),
                         "paired_base": paired(learned, controls[0], metric, samples)}
        if len(controls) > 1:
            panels[panel].update({"paired_ordinary": paired(learned, controls[1], metric, samples),
                                  "exact_base": equal(learned, controls[0]), "exact_ordinary": equal(learned, controls[1])})
    report = {"pins": {str(p): sha(p) for p in refs}, "panels": panels}
    write_json(SUMMARY, report)
    print(panels, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", choices=("cold", "freeze", "sort", "broad", "human", "math", "summarize"))
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--role", choices=ROLES, default=fitted.ROLE)
    args = parser.parse_args()
    if args.panel == "cold":
        cold(args.gpu)
    elif args.panel == "freeze":
        print(evaluation_protocol()["admitted"], flush=True)
    elif args.panel == "summarize":
        summarize()
    else:
        evaluate(args.role, args.panel, args.gpu)
