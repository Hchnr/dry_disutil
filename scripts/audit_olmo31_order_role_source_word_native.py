"""Complete unchanged held loops under the already diagnosed source wording."""

import argparse
from pathlib import Path

import torch

from scripts import audit_olmo31_order_role_prefix_syntax as syntax
from scripts import eval_olmo31_order_role_frontier as frontier
from scripts.ifeval_run import sha, write_json

prior, study, REPORT = frontier.previous, frontier.study, frontier.REPORT
ROLE = "shared_teacher_role_frontier"
LOCK = REPORT / "source_word_native_protocol.json"


def freeze():
    if LOCK.exists():
        return study.leases.pinned(LOCK)
    original = frontier.freeze()["initial"]
    refs = (Path(__file__), Path(syntax.__file__), syntax.OUT, frontier.LOCK, prior.path(ROLE, "held_anchored"))
    data = {"pins": {str(p): sha(p) for p in refs}, "held": original["held"], "cap": original["anchored_cap"],
            "shapes": original["shapes"],
            "scope": "Post-hoc mechanism check after original wording and weights are frozen. Retain the held "
                     "loops and assertions, exchange only equivalent order clauses with diagnosed source wording, "
                     "then freely complete and execute under both batch shapes. No source/held model selection."}
    write_json(LOCK, data)
    return data


@torch.inference_mode()
def run(role, gpu):
    setup = freeze()
    out = REPORT / f"{role}_held_source_word_native.json"
    if out.exists():
        return study.leases.pinned(out)
    plan = study.freeze()
    refs = [LOCK]
    if role == ROLE:
        spec = REPORT / f"{role}_candidate.json"
        candidate = study.leases.pinned(spec)["model"]
        plan = plan | {"models": plan["models"] | {role: candidate}}
        refs.append(spec)
    results = {}
    with study.leases.gpu_lease(gpu) as device:
        torch.use_deterministic_algorithms(True)
        torch.set_float32_matmul_precision("highest")
        model, tok = study.open_role(plan, role, device)
        tasks = [syntax.variant(q, tok, False, True) for q in study.READ(Path(setup["held"]))]
        for shape in setup["shapes"]:
            result, _, _ = prior.guard.generate(model, tok, tasks, {"batch": shape, "cap": setup["cap"]}, plan["stops"])
            results[str(shape)] = result
            print(role, shape, sum(q["strict"] for q in result), flush=True)
    evidence = {"pins": {str(p): sha(p) for p in refs}, "role": role, "gpu": gpu, "results": results}
    write_json(out, evidence)
    return evidence


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=("freeze", "fixed_masked", ROLE))
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()
    if args.role == "freeze":
        freeze()
    else:
        run(args.role, args.gpu)
