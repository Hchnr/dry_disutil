"""Cold-check two composed edits and evaluate on the same component tests."""

import argparse
from pathlib import Path

import torch

from scripts import compose_olmo31_arithmetic_code_transport as joint
from scripts.ifeval_run import sha, verify, write_json


math_eval, code_eval, study = joint.math_eval, joint.code_eval, joint.study
guard, suite = code_eval.guard, code_eval.suite
REPORT = joint.REPORT
COLD = REPORT / "cold.json"
ROLE = "joint_arithmetic_code"


def setup():
    previous = study.freeze()
    physical = study.leases.pinned(joint.MODEL)
    return previous | {"models": previous["models"] | {ROLE: physical}}


def math_witness(net, tok):
    qualification = math_eval.qualification
    margin, guarded = qualification.MARGIN, qualification.guarded
    transport, pilot = qualification.transport, qualification.PILOT
    fit = pilot.READ(margin.OUT)
    raw_path = margin.WORK / "raw.json"
    verify(raw_path, fit["raw_sha256"])
    reference = {row["id"]: row for row in pilot.READ(raw_path)["cold"]["teacher_correct"]}
    items = [a for a in transport.freeze()["cases"] if a["question"]["id"] in fit["witnesses"]]
    decoded = guarded.free_pair(net, tok, qualification.BASE.freeze(), items)
    outcomes = {}
    for row in decoded:
        key = row["id"]
        outcomes[key] = {"strict": bool(row["trace"]["strict"]),
                         "exact_prefix": bool(row["exact_prefix"]),
                         "matches_arithmetic_model": pilot.all_tokens(row["trace"]) == pilot.all_tokens(reference[key]["trace"]),
                         "trace": row["trace"]}
    return outcomes, [margin.OUT, qualification.OUT, raw_path]


def cold(gpu):
    if COLD.exists():
        return study.leases.pinned(COLD)
    plan = setup()
    original = study.leases.pinned(code_eval.COLD)
    parameters = suite.freeze()
    cases = study.READ(Path(parameters["source"]))
    native = {}
    with study.leases.gpu_lease(gpu) as device:
        torch.use_deterministic_algorithms(True)
        torch.set_float32_matmul_precision("highest")
        model, tok = study.open_role(plan, ROLE, device)
        arithmetic, refs = math_witness(model, tok)
        for shape in parameters["batch"]:
            rows, _, _ = guard.generate(model, tok, cases, parameters | {"batch": shape}, plan["stops"])
            before = original["source"][str(shape)]["programs"]
            same = code_eval.prior.compare_exact(rows, before)
            lost = [b["id"] for a, b in zip(rows, before, strict=True) if b["strict"] and not a["strict"]]
            gained = [a["id"] for a, b in zip(rows, before, strict=True) if a["strict"] and not b["strict"]]
            native[str(shape)] = {"rows": rows, "prior_exact": same, "lost": lost, "gained": gained}
            print("joint source", shape, sum(a["strict"] for a in rows), lost, gained, flush=True)
    passed = bool(arithmetic) and all(item["strict"] and item["exact_prefix"] for item in arithmetic.values())
    passed &= not any(trace["lost"] for trace in native.values())
    paths = (Path(__file__), joint.LOCK, joint.MODEL, code_eval.COLD, *refs)
    result = {"pins": {str(p): sha(p) for p in paths}, "math": arithmetic, "code": native,
              "cold_passed": passed, "gpu": gpu}
    write_json(COLD, result)
    print("joint cold", passed, {k: (v["strict"], v["matches_arithmetic_model"]) for k, v in arithmetic.items()},
          flush=True)
    return result


def evaluate(gpu, panel):
    gate = study.leases.pinned(COLD)
    if not gate["cold_passed"]:
        raise ValueError("The joint artifact did not preserve both cold source components")
    path = REPORT / f"held_{panel}.json"
    if path.exists():
        return study.leases.pinned(path)
    plan = setup()
    code = code_eval.evaluation_protocol()
    math = math_eval.freeze()
    with study.leases.gpu_lease(gpu) as device:
        torch.use_deterministic_algorithms(True)
        torch.set_float32_matmul_precision("highest")
        model, tok = study.open_role(plan, ROLE, device)
        if panel == "code":
            cases = study.READ(Path(code["held"]))
            original = suite.freeze()
            rows = {}
            for shape in original["batch"]:
                rows[str(shape)], _, _ = guard.generate(model, tok, cases, original | {"batch": shape}, plan["stops"])
                print("joint code", shape, sum(r["strict"] for r in rows[str(shape)]), flush=True)
        else:
            rows = []
            with math_eval.MARGIN.guarded.olmo_layer_rope(model):
                for offset in range(0, len(math["cases"]), math["batch"]):
                    batch = math["cases"][offset:offset + math["batch"]]
                    rows.extend(math_eval.BASE.prior.TRIAL.run_batch(model, tok, batch, math))
                    print("joint math progress", len(rows), "/", len(math["cases"]), flush=True)
    refs = (Path(__file__), COLD, joint.MODEL, code_eval.HELD, math_eval.LOCK)
    result = {"pins": {str(p): sha(p) for p in refs}, "panel": panel, "rows": rows, "gpu": gpu}
    write_json(path, result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("cold", "code", "math"))
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()
    cold(args.gpu) if args.stage == "cold" else evaluate(args.gpu, args.stage)
