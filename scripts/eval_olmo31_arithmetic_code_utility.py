"""Use the existing full HumanEval and MBPP regression protocols after composition."""

import argparse
from pathlib import Path

import numpy as np
import torch

from drydistill import generation
from scripts import eval_olmo31_arithmetic_code_transport as full
from scripts.ifeval_run import sha, write_json


study, code, suite, guard = full.study, full.code_eval, full.suite, full.guard
OUT = full.REPORT / "code_regressions.json"


def run(gpu):
    if OUT.exists():
        return study.leases.pinned(OUT)
    if not study.leases.pinned(full.COLD)["cold_passed"]:
        raise ValueError("Cold source admission is required")
    plan, rules = full.setup(), code.evaluation_protocol()
    held_guard = guard.freeze()
    refs = [full.COLD, full.joint.MODEL, code.HELD]
    data = {}
    rng = np.random.default_rng(202612201602)
    with study.leases.gpu_lease(gpu) as device:
        torch.use_deterministic_algorithms(True)
        torch.set_float32_matmul_precision("highest")
        model, tok = study.open_role(plan, full.ROLE, device)
        for task in ("human", "canary"):
            if task == "human":
                settings = rules["human"]
                inputs = generation.load_rows("humaneval")
                if [r["id"] for r in inputs] != settings["ids"]:
                    raise ValueError("HumanEval prompt identities changed")
                inputs = [q | {"input_ids": tok.encode(q["question"], add_special_tokens=False).ids,
                               "category": "code"} for q in inputs]
                reference = study.REPORT / "fixed_masked_humaneval_guard.json"
            else:
                settings, inputs = held_guard, guard.cases(held_guard, "canary")
                reference = code.prior.previous.REPORT / "fixed_masked_canary.json"
            baseline = study.leases.pinned(reference)["rows"]
            rows, _, _ = guard.generate(model, tok, inputs, settings, plan["stops"])
            if task == "human":
                endings = set(plan["stops"])
                before = [q | {"natural_eos": q["eos"]} for q in baseline]
                after = [q | {"tokens": q["tokens"][:-1] if q["tokens"] and q["tokens"][-1] in endings else q["tokens"]}
                         for q in rows]
            else:
                before, after = baseline, rows
            exact = code.prior.compare_exact(after, before)
            change = np.asarray([int(a["correct"]) - int(b["correct"]) for a, b in zip(after, before, strict=True)])
            samples = rng.integers(len(change), size=(20000, len(change)))
            data[task] = {"n": len(rows), "correct": sum(q["correct"] for q in rows),
                          "strict": sum(q["strict"] for q in rows), "baseline_correct": sum(q["correct"] for q in baseline),
                          "exact": sum(exact.values()),
                          "gains": [q["id"] for q, d in zip(rows, change) if d > 0],
                          "losses": [q["id"] for q, d in zip(rows, change) if d < 0],
                          "ci95_pp": (100 * np.quantile(change[samples].mean(1), [.025, .975])).tolist(), "rows": rows}
            refs.append(reference)
            print("joint utility", task, data[task]["correct"], "/", len(rows), "exact", sum(exact.values()), flush=True)
    result = {"pins": {str(p): sha(p) for p in (Path(__file__), *refs)}, "panels": data, "gpu": gpu}
    write_json(OUT, result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, default=7)
    run(parser.parse_args().gpu)
