"""Score both single edits on the other domain for a paired factorial."""

import argparse
from pathlib import Path

import torch

from scripts import eval_olmo31_arithmetic_code_transport as full
from scripts.ifeval_run import sha, write_json


joint, code, math = full.joint, full.code_eval, full.math_eval
study, suite, guard = full.study, full.suite, full.guard
ARM = "cross_component"


def run(panel, gpu):
    if not study.leases.pinned(full.COLD)["cold_passed"]:
        raise ValueError("Joint source paths failed the native gate")
    report = joint.REPORT / f"{ARM}_{panel}.json"
    if report.exists():
        return study.leases.pinned(report)
    math_plan, code_plan = math.freeze(), code.evaluation_protocol()
    previous = study.freeze()
    spec = study.leases.pinned(code.fit.PROOF)["model"] if panel == "math" else study.READ(math.EXP.REPORT)
    plan = previous | {"models": previous["models"] | {ARM: spec}}
    with study.leases.gpu_lease(gpu) as device:
        torch.use_deterministic_algorithms(True)
        torch.set_float32_matmul_precision("highest")
        model, tok = study.open_role(plan, ARM, device)
        if panel == "code":
            cases, settings = study.READ(Path(code_plan["held"])), suite.freeze()
            output = {}
            for batch in settings["batch"]:
                output[str(batch)], _, _ = guard.generate(model, tok, cases, settings | {"batch": batch},
                                                           plan["stops"])
                print(ARM, panel, batch, flush=True)
        else:
            output = []
            with math.MARGIN.guarded.olmo_layer_rope(model):
                size = math_plan["batch"]
                for start in range(0, len(math_plan["cases"]), size):
                    cases = math_plan["cases"][start:start + size]
                    output.extend(math.BASE.prior.TRIAL.run_batch(model, tok, cases, math_plan))
                    print(ARM, panel, len(output), flush=True)
    refs = (Path(__file__), full.COLD, joint.MODEL, code.fit.PROOF, code.HELD, math.EXP.REPORT, math.LOCK)
    result = {"pins": {str(p): sha(p) for p in refs}, "panel": panel, "rows": output, "gpu": gpu,
              "component_weights_sha256": spec["weights_sha256"]}
    write_json(report, result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", choices=("code", "math"))
    parser.add_argument("--gpu", type=int, required=True)
    args = parser.parse_args()
    run(args.panel, args.gpu)
