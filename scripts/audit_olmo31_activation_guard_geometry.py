"""Audit the physical BF16 FFN updates independently of solve coefficients."""

from pathlib import Path

import torch
from safetensors import safe_open

from scripts import eval_olmo31_sorting_activation_guard as code
from scripts.ifeval_run import sha, verify, write_json


def run():
    timing = code.fit.ARMS
    baseline_role, anchor = "fixed_masked", code.onset_eval.fit.ROLE
    roles = (anchor, *timing)
    specs = {r: code.plans(r)["models"][r] for r in (*roles, baseline_role)}
    key = specs[anchor]["altered_tensors"][0]
    outputs = {}
    for role, spec in specs.items():
        path = Path(spec["path"]) / "model.safetensors"
        verify(path, spec["weights_sha256"])
        with safe_open(path, framework="pt", device="cpu") as data:
            outputs[role] = data.get_tensor(key)
    parent = outputs.pop(baseline_role)
    dots = torch.zeros((len(roles), len(roles)), dtype=torch.float64)
    counts = torch.zeros(len(roles), dtype=torch.int64)
    for start in range(0, parent.shape[0], 128):
        subset = slice(start, start + 128)
        orig = parent[subset].double()
        deltas = torch.stack([(outputs[role][subset].double() - orig).flatten() for role in roles])
        dots += deltas @ deltas.T
        counts += deltas.ne(0).sum(1)
    norms = dots.diag().sqrt()
    cosine = dots / (norms[:, None] * norms)
    paths = (Path(__file__), code.fit.LOCK, code.onset_eval.fit.OUT,
             *(code.REPORT / f"{r}.json" for r in timing))
    result = {"pins": {str(path): sha(path) for path in paths}, "matrix": key, "roles": roles,
              "frob": dict(zip(roles, norms.tolist(), strict=True)),
              "changed_coordinates": dict(zip(roles, counts.tolist(), strict=True)), "cosine": cosine.tolist()}
    write_json(code.REPORT / "physical_geometry.json", result)
    print({key: result[key] for key in ("roles", "changed_coordinates", "cosine")}, flush=True)


if __name__ == "__main__":
    run()
