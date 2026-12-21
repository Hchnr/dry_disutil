"""Check original code and math regression panels for the eligible role edit."""

import argparse
from pathlib import Path

import torch

from drydistill import generation
from scripts import eval_olmo31_order_role_frontier as frontier
from scripts.ifeval_run import sha, write_json

design, study, REPORT = frontier.previous.design, frontier.study, frontier.REPORT
ROLE = "shared_teacher_role_frontier"


def generate_math(model, tok):
    baseline = design.earlier.math
    frozen = baseline.freeze()
    rows = []
    with baseline.MARGIN.guarded.olmo_layer_rope(model):
        for i in range(0, len(frozen["cases"]), frozen["batch"]):
            block = frozen["cases"][i:i + frozen["batch"]]
            raw = baseline.BASE.prior.TRIAL.run_batch(model, tok, block, frozen)
            rows.extend(q | baseline.BASE.prior.brief(q) for q in raw)
            print("gsm8k", len(rows), flush=True)
    return rows, baseline.LOCK


def generate_code(model, tok, stops):
    previous = design.earlier.freeze()
    frozen = previous["human"]
    tasks = generation.load_rows("humaneval")
    if [q["id"] for q in tasks] != frozen["ids"]:
        raise ValueError("The locked HumanEval identity changed")
    items = [q | {"category": "code", "input_ids": tok.encode(q["question"], add_special_tokens=False).ids}
             for q in tasks]
    rows, _, _ = frontier.previous.guard.generate(model, tok, items, frozen, stops)
    return rows, design.earlier.LOCK


@torch.inference_mode()
def run(panel, gpu):
    out = REPORT / f"{ROLE}_{panel}.json"
    if out.exists():
        return study.leases.pinned(out)
    cold = REPORT / f"{ROLE}_cold_admission.json"
    if not study.leases.pinned(cold)["admitted"]:
        raise ValueError("Checkpoint failed the registered native source gate")
    candidate = REPORT / f"{ROLE}_candidate.json"
    spec = study.leases.pinned(candidate)["model"]
    original = study.freeze()
    plan = original | {"models": original["models"] | {ROLE: spec}}
    with study.leases.gpu_lease(gpu) as device:
        torch.use_deterministic_algorithms(True)
        torch.set_float32_matmul_precision("highest")
        model, tok = study.open_role(plan, ROLE, device)
        if panel == "gsm8k":
            rows, setting = generate_math(model, tok)
        else:
            rows, setting = generate_code(model, tok, plan["stops"])
    refs = (Path(__file__), cold, candidate, study.LOCK, setting)
    write_json(out, {"pins": {str(p): sha(p) for p in refs}, "role": ROLE, "panel": panel, "gpu": gpu,
                     "rows": rows, "correct": sum(q["correct"] for q in rows),
                     "strict": sum(q["strict"] for q in rows)})
    print(panel, len(rows), sum(q["correct"] for q in rows), sum(q["strict"] for q in rows), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", choices=("gsm8k", "humaneval"))
    parser.add_argument("--gpu", type=int, default=5)
    args = parser.parse_args()
    run(args.panel, args.gpu)
