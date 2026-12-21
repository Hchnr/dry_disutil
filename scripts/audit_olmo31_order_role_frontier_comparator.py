"""Score the source-rejected student fit as a held mechanistic control."""

import argparse
from pathlib import Path

import torch

from scripts import eval_olmo31_order_role_frontier as frontier
from scripts.ifeval_run import sha, write_json

prior, study, REPORT = frontier.previous, frontier.study, frontier.REPORT
ROLE = "student_role_frontier"
LOCK = REPORT / "frontier_comparator_protocol.json"


def freeze():
    if LOCK.exists():
        return study.leases.pinned(LOCK)
    physical = REPORT / f"{ROLE}_candidate.json"
    cold = REPORT / f"{ROLE}_cold_admission.json"
    if study.leases.pinned(cold)["admitted"]:
        raise ValueError("Use ordinary held evaluation for source-qualified weights")
    refs = (Path(__file__), frontier.LOCK, physical, cold)
    protocol = {"pins": {str(p): sha(p) for p in refs}, "setup": frontier.freeze()["initial"],
                "scope": "Matched-scale student contrast with one source scan regression in B1. "
                         "The file is a mechanistic control; the candidate admission remains false."}
    write_json(LOCK, protocol)
    return protocol


@torch.inference_mode()
def run(gpu):
    setup = freeze()["setup"]
    spec = study.leases.pinned(REPORT / f"{ROLE}_candidate.json")["model"]
    plans = study.freeze()
    check = plans | {"models": plans["models"] | {ROLE: spec}}
    file = Path(setup["held"])
    with study.leases.gpu_lease(gpu) as device:
        torch.use_deterministic_algorithms(True)
        torch.set_float32_matmul_precision("highest")
        model, tok = study.open_role(check, ROLE, device)
        for panel in ("held_anchored", "held_free"):
            output = prior.path(ROLE, panel)
            if output.exists():
                study.leases.pinned(output)
                continue
            tasks = study.READ(file)
            if panel == "held_free":
                tasks = [q | {"question": q["free_prompt"], "input_ids": q["free_ids"]}
                         for q in tasks if q["style"] == 0]
            cap = setup["free_cap"] if panel == "held_free" else setup["anchored_cap"]
            results = {}
            for shape in setup["shapes"]:
                rows, _, _ = prior.guard.generate(model, tok, tasks, {"cap": cap, "batch": shape}, check["stops"])
                results[str(shape)] = rows
                print(ROLE, panel, shape, sum(q["correct"] for q in rows), sum(q["strict"] for q in rows), flush=True)
            write_json(output, {"pins": {str(p): sha(p) for p in (LOCK, file)}, "role": ROLE,
                                "panel": panel, "gpu": gpu, "results": results, "negative_control": True})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, default=2)
    run(parser.parse_args().gpu)
