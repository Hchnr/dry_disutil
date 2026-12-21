"""Cold-test extended source-only scales against the original frozen design."""

import argparse
from pathlib import Path

import torch

from scripts import audit_olmo31_order_role_dose_frontier as frontier
from scripts import eval_olmo31_order_role_contrast as previous
from scripts.ifeval_run import sha, write_json

study, REPORT = previous.study, previous.REPORT
LOCK = REPORT / "frontier_evaluation_protocol.json"


def freeze():
    if LOCK.exists():
        return study.leases.pinned(LOCK)
    original = previous.freeze()
    extra = frontier.freeze()
    refs = (Path(__file__), previous.LOCK, frontier.LOCK)
    plan = {"pins": {str(p): sha(p) for p in refs}, "initial": original, "scales": extra["doses"],
            "scope": "Use the same frozen source/held prompts, EOS criteria, and B1/B4 as the original rank-one "
                     "test. Admit a new held run only after both source cold shapes improve and lose no strict pass."}
    write_json(LOCK, plan)
    return plan


@torch.inference_mode()
def run(arm, panel, gpu):
    plan = freeze()["initial"]
    role = f"{arm}_frontier"
    target = previous.path(role, panel)
    if target.exists():
        return study.leases.pinned(target)
    spec = REPORT / f"{role}_candidate.json"
    physical = study.leases.pinned(spec)
    if not physical["cold_eligible"]:
        raise ValueError(f"{role} did not qualify under its frozen source frontier")
    refs = [LOCK, spec]
    if panel != "source_anchored":
        source, status = previous.cold_admission(role)
        if not status["admitted"]:
            raise ValueError("The extended candidate did not pass both native source shapes")
        refs.append(source)
    config = study.freeze()
    config = config | {"models": config["models"] | {role: physical["model"]}}
    task_path = Path(plan["source" if panel == "source_anchored" else "held"])
    cases = study.READ(task_path)
    refs.append(task_path)
    if panel == "held_free":
        cases = [q | {"question": q["free_prompt"], "input_ids": q["free_ids"]} for q in cases if q["style"] == 0]
    cap = plan["free_cap"] if panel == "held_free" else plan["anchored_cap"]
    scored = {}
    with study.leases.gpu_lease(gpu) as device:
        torch.use_deterministic_algorithms(True)
        torch.set_float32_matmul_precision("highest")
        model, tok = study.open_role(config, role, device)
        for shape in plan["shapes"]:
            rows, _, _ = previous.guard.generate(model, tok, cases, {"cap": cap, "batch": shape}, config["stops"])
            scored[str(shape)] = rows
            print(role, panel, shape, sum(q["correct"] for q in rows), sum(q["strict"] for q in rows), flush=True)
    result = {"pins": {str(p): sha(p) for p in refs}, "role": role, "panel": panel, "gpu": gpu,
              "cap": cap, "results": scored}
    write_json(target, result)
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("arm", choices=frontier.fit.ARMS)
    cli.add_argument("panels", nargs="+", choices=previous.PANELS)
    cli.add_argument("--gpu", type=int, default=2)
    args = cli.parse_args()
    for name in args.panels:
        run(args.arm, name, args.gpu)
