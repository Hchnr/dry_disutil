"""Verify fixed support and measure the actual BF16 suppression spectrum."""

from contextlib import ExitStack
from pathlib import Path

import torch
from safetensors import safe_open

from scripts import eval_olmo31_ffn_code_preservation as study
from scripts.ifeval_run import sha, verify, write_json
from scripts.math_code_readiness import read_json


def spectrum(delta):
    eig = torch.linalg.eigvalsh(delta.T @ delta).clamp_min_(0)
    energy = eig.sum()
    return {"squared_singular_sum": float(energy), "effective_rank": float(energy.square() / eig.square().sum()),
            "leading_32_fraction": float(eig[-32:].sum() / energy), "changed": int(delta.count_nonzero())}


@torch.inference_mode()
def run():
    study.freeze()
    verify(study.LOCK, read_json(study.FIT)["protocol_sha256"])
    roles = {"parent": study.runner.folder("donor_only"), "restore": study.ART / "restore", "uniform": study.ART / "uniform"}
    masks = {f"model.layers.{x['layer']}.mlp.down_proj.weight": (x["layer"] + 1, x["removed"])
             for x in read_json(study.factorial.native.MASKS)["ffn"]}
    checks = {"parent": read_json(study.runner.receipt("donor_only"))["weights_sha256"]}
    for role in ("restore", "uniform"):
        proof = read_json(study.REPORT / f"{role}.json")
        verify(study.LOCK, proof["protocol_sha256"])
        checks[role] = proof["weights_sha256"]
    for role, model in roles.items():
        verify(model / "model.safetensors", checks[role])
    rows = {}
    with ExitStack() as contexts:
        handles = {r: contexts.enter_context(safe_open(p / "model.safetensors", framework="pt", device="cpu"))
                   for r, p in roles.items()}
        reference = handles.pop("parent")
        keys = reference.keys()
        if any(f.keys() != keys for f in handles.values()):
            raise ValueError("Stock physical tensor inventories disagree")
        for name in keys:
            original = reference.get_tensor(name)
            later = {r: h.get_tensor(name) for r, h in handles.items()}
            if name not in masks:
                if any(not torch.equal(value.view(torch.int16), original.view(torch.int16)) for value in later.values()):
                    raise ValueError(f"An unselected tensor changed: {name}")
                continue
            layer, columns = masks[name]
            columns = torch.tensor(columns)
            selected = torch.zeros(original.shape[1], dtype=torch.bool)
            selected[columns] = True
            for role, value in later.items():
                if not torch.equal(value[:, ~selected].view(torch.int16), original[:, ~selected].view(torch.int16)):
                    raise ValueError(f"A coefficient outside the 128 selected columns changed: {role}/{name}")
            delta = {r: (w.index_select(1, columns).float() - original.index_select(1, columns).float()).double()
                     for r, w in later.items()}
            a, b = delta["restore"], delta["uniform"]
            rows[str(layer)] = {r: spectrum(v) for r, v in delta.items()} | {
                "cosine": float((a * b).sum() / (a.norm() * b.norm()))}
    result = {"protocol_sha256": sha(study.LOCK), "script_sha256": sha(Path(__file__)), "source_weights": checks,
              "stock_tensors": len(keys), "verified_unchanged_outside_support": True, "layers": rows}
    write_json(study.REPORT / "weight_audit.json", result)
    print("Verified all", len(keys), "tensors, including", len(rows), "selected FFN matrices", flush=True)


if __name__ == "__main__":
    run()
