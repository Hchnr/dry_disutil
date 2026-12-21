"""Capture native return-site geometry for the word-multiset source pairs."""

import argparse
from pathlib import Path

import numpy as np
import torch

from drydistill.olmo_rope import olmo_layer_rope
from scripts import audit_olmo31_order_role_source as native
from scripts import olmo31_order_role_balanced_source as design
from scripts.ifeval_run import sha, write_json

study, REPORT, WORK = design.study, design.REPORT, design.WORK


def capture_path(role):
    return REPORT / f"{role}_source_geometry.json"


@torch.inference_mode()
def run(role, gpu):
    target = capture_path(role)
    if target.exists():
        return study.leases.pinned(target)
    protocol, plan = design.freeze(), study.freeze()
    casefile = Path(protocol["source"])
    tasks = study.READ(casefile)
    inputs, rows = {}, []
    with study.leases.gpu_lease(gpu) as device:
        torch.use_deterministic_algorithms(True)
        torch.set_float32_matmul_precision("highest")
        model, _ = study.open_role(plan, role, device)
        with olmo_layer_rope(model):
            for i in range(0, len(tasks), protocol["probe_batch"]):
                result, states = native.probe(model, tasks[i:i + protocol["probe_batch"]], plan["stops"])
                rows.extend(result)
                for name, value in states.items():
                    inputs.setdefault(name, []).append(value)
    arrays = WORK / f"{role}_source_geometry.npz"
    np.savez(arrays, **{k: torch.cat(v).contiguous().view(torch.int16).numpy() for k, v in inputs.items()})
    refs = (Path(__file__), Path(native.__file__), design.LOCK, study.LOCK, casefile, arrays)
    summary = {mode: sum(q["strict_choice"] for q in rows if q["mode"] == mode) for mode in design.MODES}
    result = {"pins": {str(p): sha(p) for p in refs}, "role": role, "gpu": gpu, "rows": rows, "states": str(arrays),
              "native_choices": summary, "input_tokens": sum(len(q["input_ids"]) for q in tasks)}
    write_json(target, result)
    print(role, summary, result["input_tokens"], flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=design.old.MODELS)
    parser.add_argument("--gpu", type=int, required=True)
    options = parser.parse_args()
    run(options.role, options.gpu)
