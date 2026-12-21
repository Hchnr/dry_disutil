"""Cold-reload a physical FFN candidate and score paired independent programs."""

import argparse
from pathlib import Path

import numpy as np
import torch

from drydistill import generation
from scripts import eval_olmo31_sorting_signature_paths as prior
from scripts import fit_olmo31_sorting_ffn_margins as fit
from scripts.ifeval_run import sha, write_json


source, suite, study, guard = fit.source, fit.suite, fit.study, fit.guard
REPORT = fit.REPORT
COLD = REPORT / "cold.json"
HELD = REPORT / "evaluation_protocol.json"
SUMMARY = REPORT / "paired.json"
ROLES = (fit.ROLE, "fixed_masked", "context_balanced_rows", prior.candidate.ROLE, "code31", "math31")


def models():
    base = prior.models()
    proof = study.leases.pinned(fit.PROOF)
    if not proof["eligible_for_cold"]:
        raise ValueError("Native source positions did not qualify for a physical readback")
    return base | {"models": base["models"] | {fit.ROLE: proof["model"]}}


def cold(gpu):
    if COLD.exists():
        return study.leases.pinned(COLD)
    plan = models()
    archived = suite.freeze()
    program_cases = study.READ(Path(archived["source"]))
    prefix_cases = study.cases(plan, "source")
    edited = study.leases.pinned(source.previous.LOCK)
    legacy_source = study.leases.pinned(prior.COLD)
    source_mbpp_path = guard.REPORT / "fit_activations.json"
    baseline_mbpp = study.leases.pinned(source_mbpp_path)["rows"]
    settings = guard.freeze()
    traces = {}
    refs = [source.LOCK, fit.PROOF, source.previous.LOCK, prior.COLD, source_mbpp_path, Path(__file__)]
    with study.leases.gpu_lease(gpu) as device:
        torch.set_float32_matmul_precision("highest")
        torch.use_deterministic_algorithms(True)
        model, tok = study.open_role(plan, fit.ROLE, device)
        for shape in archived["batch"]:
            prefix, _ = study.generate(model, tok, prefix_cases, plan, shape)
            rows, _, _ = guard.generate(model, tok, program_cases, archived | {"batch": shape}, plan["stops"])
            by_id = {r["id"]: r for r in rows}
            original_path = suite.REPORT / f"fixed_masked_source_b{shape}.json"
            original = study.leases.pinned(original_path)["rows"]
            refs.append(original_path)
            intended = edited["paths"][str(shape)]
            targets = {r["id"]: {"strict": by_id[r["id"]]["strict"],
                                  "exact": by_id[r["id"]]["tokens"] == r["tokens"]} for r in intended}
            unchanged = {r["id"]: by_id[r["id"]]["tokens"] == r["tokens"] and by_id[r["id"]]["strict"]
                         for r in original if r["strict"]}
            earlier = legacy_source["shapes"][str(shape)]["prefix"]
            preserve_prefix = all(x["id"] == y["id"] and (not x["strict"] or y["strict"])
                                  for x, y in zip(earlier, prefix, strict=True))
            traces[str(shape)] = {"programs": rows, "prefix": prefix, "source_targets": targets,
                                  "original_successes": unchanged, "prefix_successes_retained": preserve_prefix}
            print("cold", shape, "valid programs", sum(row["strict"] for row in rows), "target paths exact",
                  sum(t["exact"] for t in targets.values()), "/", len(targets), flush=True)
        neutral, _, _ = guard.generate(model, tok, guard.cases(settings, "fit"), settings, plan["stops"])
    exact = prior.compare_exact(neutral, baseline_mbpp)
    no_lost_mbpp = all(a["id"] == b["id"] and (not b["correct"] or a["correct"])
                       for a, b in zip(neutral, baseline_mbpp, strict=True))
    recovery = set.intersection(*(set(q for q, p in result["source_targets"].items() if p["strict"])
                                  for result in traces.values()))
    old_retained = all(all(t["original_successes"].values()) and t["prefix_successes_retained"]
                       for t in traces.values())
    data = {"pins": {str(p): sha(p) for p in refs}, "source": traces, "MBPP_source": neutral,
            "MBPP_exact": exact, "paired_recovery": sorted(recovery), "no_lost_MBPP_correct": no_lost_mbpp,
            "cold_passed": len(recovery) >= 2 and old_retained and no_lost_mbpp,
            "gpu": gpu}
    write_json(COLD, data)
    print("cold result", len(recovery), "MBPP exact", sum(exact.values()), "/", len(exact),
          "passed", data["cold_passed"], flush=True)
    return data


def evaluation_protocol():
    if HELD.exists():
        return study.leases.pinned(HELD)
    cold_result = study.leases.pinned(COLD)
    plan = models()
    fixed = source.freeze()
    original = study.REPORT / "humaneval_guard_protocol.json"
    human = study.leases.pinned(original)
    refs = (Path(__file__), COLD, source.LOCK, fit.PROOF, original)
    lock = {"pins": {str(p): sha(p) for p in refs}, "roles": list(ROLES),
            "models": {k: plan["models"][k] for k in ROLES}, "held": fixed["holdout"],
            "human": {"batch": human["batch"], "cap": human["cap"], "ids": human["case_ids"]},
            "cold_admitted": cold_result["cold_passed"], "seed": 20122026, "draws": 20000,
            "scope": "Twelve new author-function clusters, syntax-only prompt plus complete specifications, "
                     "natural EOS, B1 and B4. Compare fixed fusion, prior guarded models and both teachers. "
                     "The previously exposed full HumanEval and MBPP canary are fixed regression checks."}
    write_json(HELD, lock)
    return lock


def evaluate(gpu, role, task):
    lock, plan = evaluation_protocol(), models()
    if task == "held" and not lock["cold_admitted"]:
        raise ValueError("The new author panel requires recovery without lost source successes")
    output = REPORT / f"{role}_{task}.json"
    if output.exists():
        return study.leases.pinned(output)
    pack = {}
    archived = suite.freeze()
    with study.leases.gpu_lease(gpu) as device:
        torch.set_float32_matmul_precision("highest")
        torch.use_deterministic_algorithms(True)
        model, tok = study.open_role(plan, role, device)
        if task == "held":
            cases = study.READ(Path(lock["held"]))
            for shape in archived["batch"]:
                rows, _, _ = guard.generate(model, tok, cases, archived | {"batch": shape}, plan["stops"])
                pack[str(shape)] = rows
                print(role, task, shape, sum(r["strict"] for r in rows), "/", len(rows), flush=True)
        else:
            settings = lock["human"] if task == "human" else guard.freeze()
            if task == "human":
                cases = generation.load_rows("humaneval")
                if [r["id"] for r in cases] != settings["ids"]:
                    raise ValueError("Original HumanEval case order differs")
                cases = [r | {"category": "code",
                              "input_ids": tok.encode(r["question"], add_special_tokens=False).ids} for r in cases]
            else:
                cases = guard.cases(settings, "canary")
            pack["whole"], _, _ = guard.generate(model, tok, cases, settings, plan["stops"])
            print(role, task, sum(r["correct"] for r in pack["whole"]), "/", len(pack["whole"]), flush=True)
    report = {"pins": {str(HELD): sha(HELD)}, "role": role, "task": task, "rows": pack, "gpu": gpu}
    write_json(output, report)
    return report


def summarize():
    lock = evaluation_protocol()
    refs = [Path(__file__), HELD]
    panels = {}
    rng = np.random.default_rng(lock["seed"])
    if lock["cold_admitted"]:
        cases = study.READ(Path(lock["held"]))
        expected = [q["id"] for q in cases]
        families = sorted({q["family"] for q in cases})
        counts, values = {}, {}
        for role in lock["roles"]:
            path = REPORT / f"{role}_held.json"
            raw = study.leases.pinned(path)["rows"]
            if any([a["id"] for a in rows] != expected for rows in raw.values()):
                raise ValueError("Independent scoring changed the paired case order")
            both = [a["strict"] and b["strict"] for a, b in zip(raw["4"], raw["1"], strict=True)]
            paired = list(zip(cases, both, strict=True))
            counts[role] = {mode: sum(p for q, p in paired if q["mode"] == mode) for mode in ("index", "visit")}
            values[role] = np.array([np.mean([p for q, p in paired if q["family"] == family]) for family in families])
            refs.append(path)
        selected = values[fit.ROLE]
        draws = rng.integers(len(families), size=(lock["draws"], len(families)))
        ci = {}
        for label in ("fixed_masked", "context_balanced_rows", prior.candidate.ROLE, "best_teacher"):
            baselines = [values["code31"], values["math31"]] if label == "best_teacher" else [values[label]]
            deltas = 100 * (selected[draws].mean(1) - np.maximum.reduce([b[draws].mean(1) for b in baselines]))
            ci[label] = {"points": float(100 * (selected.mean() - max(b.mean() for b in baselines))),
                         "ci95": np.quantile(deltas, [.025, .975]).tolist()}
        panels.update({"held_both": counts, "held_paired": ci})
    for task in ("human", "canary"):
        new = REPORT / f"{fit.ROLE}_{task}.json"
        if not new.exists():
            continue
        old = (study.REPORT / "fixed_masked_humaneval_guard.json" if task == "human" else
               prior.previous.REPORT / "fixed_masked_canary.json")
        new_rows = study.leases.pinned(new)["rows"]["whole"]
        old_rows = study.leases.pinned(old)["rows"]
        refs.extend((new, old))
        if task == "human":
            stops = set(study.freeze()["stops"])
            old_rows = [q | {"natural_eos": q["eos"]} for q in old_rows]
            new_rows = [q | {"tokens": q["tokens"][:-1] if q["tokens"] and q["tokens"][-1] in stops else q["tokens"]}
                        for q in new_rows]
        match = prior.compare_exact(new_rows, old_rows)
        deltas = np.array([int(a["correct"]) - int(b["correct"]) for a, b in zip(new_rows, old_rows, strict=True)])
        draws = rng.integers(len(deltas), size=(lock["draws"], len(deltas)))
        panels[task] = {"n": len(new_rows), "exact": sum(match.values()), "correct": sum(q["correct"] for q in new_rows),
                        "strict": sum(q["strict"] for q in new_rows), "base_correct": sum(q["correct"] for q in old_rows),
                        "paired_ci95": (100 * np.quantile(deltas[draws].mean(1), [.025, .975])).tolist(),
                        "gains": [q["id"] for q, d in zip(new_rows, deltas) if d > 0],
                        "losses": [q["id"] for q, d in zip(new_rows, deltas) if d < 0]}
    data = {"pins": {str(p): sha(p) for p in refs}, "panels": panels}
    write_json(SUMMARY, data)
    print(panels, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("cold", "freeze", "held", "human", "canary", "summarize"))
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--role", choices=ROLES, default=fit.ROLE)
    args = p.parse_args()
    if args.stage == "cold":
        cold(args.gpu)
    elif args.stage == "freeze":
        print(evaluation_protocol()["cold_admitted"], flush=True)
    elif args.stage == "summarize":
        summarize()
    else:
        evaluate(args.gpu, args.role, args.stage)
