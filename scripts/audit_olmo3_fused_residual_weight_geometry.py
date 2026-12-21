"""Verify the physical residual fold and relate its scale to coordinate support."""

import argparse
from pathlib import Path

import torch
from safetensors import safe_open

from scripts import olmo3_fold_fused_compression_residual as fold
from scripts.ifeval_run import sha, verify, write_json


def audit(candidate):
    plan = fold.freeze()
    original = plan["source"][fold.COMPACT]
    altered = fold.panel.read(candidate)
    model = altered.get("model", altered.get("body"))
    before, after = Path(original["path"]), Path(model["path"])
    for name, expected in original["files"].items():
        verify(before / name, expected)
    for name, expected in model["files"].items():
        verify(after / name, expected)
    changed = {}
    untouched, changed_count = 0, 0
    with (
        safe_open(before / "model.safetensors", framework="pt", device="cpu") as source,
        safe_open(after / "model.safetensors", framework="pt", device="cpu") as material,
    ):
        keys = source.keys()
        if set(keys) != set(material.keys()):
            raise ValueError("Checkpoint inventory differs")
        for k in keys:
            raw = source.get_tensor(k)
            exported = material.get_tensor(k)
            if raw.shape != exported.shape or raw.dtype != exported.dtype:
                raise ValueError(f"Weight shape/dtype changed at {k}")
            if torch.equal(raw, exported):
                untouched += 1
                continue
            left = raw.float().flatten()
            delta = exported.float().flatten() - left
            count = int(delta.count_nonzero())
            changed_count += count
            n = max(1, len(delta) // 100)
            sparse = left.abs().topk(n, sorted=False).indices
            d_energy = float(delta.square().sum(dtype=torch.float64))
            changed[k] = {"coordinates": len(delta), "changed_coordinates": count,
                          "relative_weight_frobenius": (d_energy / float(left.square().sum(dtype=torch.float64)))**.5,
                          "update_energy_on_top_1pct_original_weight": float(delta[sparse].square().sum()) / d_energy,
                          "update_energy_on_top_1pct_update": float(delta.abs().topk(n, sorted=False).values.square().sum())
                                                            / d_energy}
    if set(changed) != set(model["changed_tensors"]):
        raise ValueError("Changed BF16 inventory disagrees with the intended writeback")
    output = candidate.parent / "physical_weight_geometry.json"
    write_json(output, {"candidate_sha256": sha(candidate), "original_protocol_sha256": sha(fold.LOCK),
                        "physical_parameters": model["parameters"], "unchanged_tensor_count": untouched,
                        "changed_tensor_count": len(changed), "changed_bf16_coordinates": changed_count,
                        "physical_model_bytes": sum((after / f).stat().st_size for f in model["shards"]),
                        "original_model_bytes": sum((before / f).stat().st_size for f in model["shards"]),
                        "per_tensor": changed, "method": "All tensors from both actual BF16 packages compared exactly. "
                        "Each changed matrix is independently flattened before taking the top 1% coordinates."})
    print(output, len(changed), untouched, changed_count, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--candidate", type=Path, default=fold.CANDIDATE)
    audit(cli.parse_args().candidate)
