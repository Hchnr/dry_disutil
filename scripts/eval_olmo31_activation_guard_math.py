"""Check math retention after a code activation-covariance writeback."""

import argparse
from pathlib import Path

import numpy as np
import torch

from scripts import eval_olmo31_sorting_activation_guard as code
from scripts.ifeval_run import sha, write_json

math = code.prior.math_eval
study = code.study


@torch.inference_mode()
def run(role, gpu):
    path = code.REPORT / f"{role}_math.json"
    if path.exists():
        return study.leases.pinned(path)
    cold = code.REPORT / f"{role}_cold.json"
    if not study.leases.pinned(cold)["admitted"]:
        raise ValueError("Math regression requires a complete native cold source result")
    settings = math.freeze()
    plans = code.plans(role)
    rows = []
    with study.leases.gpu_lease(gpu) as device:
        torch.use_deterministic_algorithms(True)
        torch.set_float32_matmul_precision("highest")
        model, tok = study.open_role(plans, role, device)
        with math.MARGIN.guarded.olmo_layer_rope(model):
            for i in range(0, len(settings["cases"]), settings["batch"]):
                tasks = settings["cases"][i:i + settings["batch"]]
                generated = math.BASE.prior.TRIAL.run_batch(model, tok, tasks, settings)
                rows.extend(q | math.BASE.prior.brief(q) for q in generated)
                print(role, "math regression", len(rows), flush=True)
    controls = {"fixed_masked": math.REPORT / "fixed_masked.json",
                code.onset_eval.fit.ROLE: code.onset_eval.report / f"{code.onset_eval.fit.ROLE}_math.json"}
    paired = {}
    samples = np.random.default_rng(202612201307).integers(len(rows), size=(20000, len(rows)))
    for label, reference in controls.items():
        raw = study.READ(reference)["rows"]
        old = raw["whole"] if isinstance(raw, dict) else raw
        paired[label] = code.prior.paired(rows, old, "strict", samples)
    refs = (Path(__file__), cold, code.LOCK, math.LOCK, *controls.values())
    result = {"pins": {str(p): sha(p) for p in refs}, "role": role, "gpu": gpu,
              "scope": "Previously frozen GSM8K regression. No selection of activation metric or dose uses it.",
              "rows": rows, "paired": paired}
    write_json(path, result)
    print(role, "math regression", paired, flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=code.fit.ARMS)
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()
    run(args.role, args.gpu)
