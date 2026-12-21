"""Cold-reload the signature-path model and score the sealed independent programs."""

import argparse
from pathlib import Path

import torch

from drydistill import generation
from scripts import compile_olmo31_sorting_signature_paths as candidate
from scripts import eval_olmo31_sorting_context_guard as previous
from scripts import expand_olmo31_sorting_signature_competitors as expanded
from scripts import publish_olmo31_sorting_signature_high_dose as higher_dose
from scripts.ifeval_run import sha, write_json


suite, study, guard = candidate.suite, candidate.study, candidate.guard
COLD = suite.REPORT / "path_cold_source.json"
LOCK = suite.REPORT / "path_held_protocol.json"
ROLES = (candidate.ROLE, *previous.ROLES)


def models():
    _, fitted = physical_proof()
    if not fitted["passed"]:
        raise ValueError("The whole-program paths did not qualify for physical evaluation")
    plan = previous.models()
    return plan | {"models": plan["models"] | {candidate.ROLE: fitted["model"]}}


def physical_proof():
    for reference in (candidate.PROOF, expanded.PROOF, higher_dose.PROOF):
        if reference.exists():
            proof = study.leases.pinned(reference)
            if proof["passed"]:
                return reference, proof
    return candidate.PROOF, study.leases.pinned(candidate.PROOF)


def compare_exact(actual, reference):
    if [r["id"] for r in actual] != [r["id"] for r in reference]:
        raise ValueError("Native rows no longer correspond")
    return {a["id"]: a["tokens"] == b["tokens"] and a["natural_eos"] == b["natural_eos"]
            for a, b in zip(actual, reference, strict=True)}


def cold(gpu):
    if COLD.exists():
        return study.leases.pinned(COLD)
    rules, plan = suite.freeze(), models()
    native = guard.freeze()
    path_design = study.leases.pinned(candidate.LOCK)
    known = study.cases(plan, "source")
    signature = study.READ(Path(rules["source"]))
    trace_file = guard.REPORT / "fit_activations.json"
    neutral_target = study.leases.pinned(trace_file)["rows"]
    original_cold = study.leases.pinned(previous.COLD)
    traces = {}
    proof_path, _ = physical_proof()
    refs = [suite.LOCK, proof_path, candidate.LOCK, trace_file, previous.COLD, Path(__file__)]
    with study.leases.gpu_lease(gpu) as device:
        torch.set_float32_matmul_precision("highest")
        torch.use_deterministic_algorithms(True)
        model, tok = study.open_role(plan, candidate.ROLE, device)
        for shape in rules["batch"]:
            prefix, _ = study.generate(model, tok, known, plan, shape)
            whole, _, _ = guard.generate(model, tok, signature, rules | {"batch": shape}, plan["stops"])
            baseline_path = suite.REPORT / f"fixed_masked_source_b{shape}.json"
            base = study.leases.pinned(baseline_path)["rows"]
            refs.append(baseline_path)
            paired = {row["id"]: row for row in whole}
            original = original_cold["source"][str(shape)]
            prefix_pass = all(a["id"] == b["id"] and (not a["strict"] or b["strict"])
                              for a, b in zip(original, prefix, strict=True))
            protected = {r["id"]: paired[r["id"]]["tokens"] == r["tokens"]
                         and paired[r["id"]]["natural_eos"] == r["natural_eos"] for r in base if r["strict"]}
            targets = {a["id"]: paired[a["id"]]["tokens"] == a["tokens"] and paired[a["id"]]["strict"]
                       for a in path_design["paths"][str(shape)]}
            traces[str(shape)] = {"prefix_successes_retained": prefix_pass, "prior_signature_exact": protected,
                                  "forced_signature_exact": targets, "prefix": prefix, "signature": whole}
            print("cold whole", shape, sum(r["strict"] for r in whole), "forced",
                  sum(targets.values()), "/", len(targets), flush=True)
        neutral, _, _ = guard.generate(model, tok, guard.cases(native, "fit"), native, plan["stops"])
    exact = compare_exact(neutral, neutral_target)
    passed = all(exact.values()) and all(
        x["prefix_successes_retained"] and all(x["forced_signature_exact"].values())
        and all(x["prior_signature_exact"].values()) for x in traces.values())
    record = {"pins": {str(path): sha(path) for path in refs}, "shapes": traces, "original_mbpp": neutral,
              "original_mbpp_exact": exact, "passed": passed, "gpu": gpu}
    write_json(COLD, record)
    print("native physical admission", passed, "MBPP", sum(exact.values()), "/", len(exact), flush=True)
    return record


def held_protocol():
    if LOCK.exists():
        return study.leases.pinned(LOCK)
    if not study.leases.pinned(COLD)["passed"]:
        raise ValueError("The independent comparison requires cold admission")
    plan, rules = models(), suite.freeze()
    prior = study.REPORT / "humaneval_guard_protocol.json"
    human = study.leases.pinned(prior)
    proof_path, _ = physical_proof()
    refs = (COLD, proof_path, suite.LOCK, prior, Path(__file__))
    locked = {"pins": {str(path): sha(path) for path in refs}, "roles": list(ROLES),
              "model_spec": {role: plan["models"][role] for role in ROLES},
              "held": rules["held"], "bootstrap_draws": 20000, "seed": 11292026,
              "human": {"batch": human["batch"], "cap": human["cap"], "ids": human["case_ids"]},
              "scope": "Count an independent program only if correct with real EOS in B1 and B4. "
                       "Function families are the paired resampling unit. HumanEval is scored separately."}
    write_json(LOCK, locked)
    return locked


def evaluate(role, gpu, task):
    rules = held_protocol()
    suite_rules, plan = suite.freeze(), models()
    report = suite.REPORT / f"path_{role}_{task}.json"
    if report.exists():
        return study.leases.pinned(report)
    pack = {}
    with study.leases.gpu_lease(gpu) as device:
        torch.set_float32_matmul_precision("highest")
        torch.use_deterministic_algorithms(True)
        model, tok = study.open_role(plan, role, device)
        if task == "held":
            cases = study.READ(Path(rules["held"]))
            for shape in suite_rules["batch"]:
                rows, _, _ = guard.generate(model, tok, cases, suite_rules | {"batch": shape}, plan["stops"])
                pack[str(shape)] = rows
                print(role, task, shape, sum(r["correct"] for r in rows), sum(r["strict"] for r in rows), flush=True)
        else:
            native = guard.freeze()
            settings = rules["human"] if task == "human" else native
            if task == "human":
                cases = generation.load_rows("humaneval")
                if [r["id"] for r in cases] != settings["ids"]:
                    raise ValueError("HumanEval panel order changed")
                cases = [row | {"category": "code",
                                 "input_ids": tok.encode(row["question"], add_special_tokens=False).ids} for row in cases]
            else:
                cases = guard.cases(native, "canary")
            pack["whole"], _, _ = guard.generate(model, tok, cases, settings, plan["stops"])
    output = {"pins": {str(LOCK): sha(LOCK)}, "role": role, "task": task, "rows": pack, "gpu": gpu}
    write_json(report, output)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("cold", "freeze", "held", "human", "canary"))
    parser.add_argument("--role", choices=ROLES, default=candidate.ROLE)
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()
    if args.stage == "cold":
        cold(args.gpu)
    elif args.stage == "freeze":
        print(held_protocol(), flush=True)
    else:
        evaluate(args.role, args.gpu, args.stage)
