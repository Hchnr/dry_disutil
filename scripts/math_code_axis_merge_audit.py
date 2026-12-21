"""Verify fixed BF16 weight bits and inspect rounding in three prespecified projections."""

import torch
from safetensors import safe_open

from drydistill.fusion_export import Weights
from scripts import math_code_axis_merge as merge
from scripts import math_code_revision as pilot
from scripts.ifeval_run import REPORTS, sha, verify, write_json
from scripts.math_code_readiness import read_json

SAMPLE = (
    "model.layers.0.self_attn.q_proj.weight",
    "model.layers.15.mlp.gate_proj.weight",
    "model.layers.31.mlp.down_proj.weight",
)
CHUNK = 1 << 20


def unchanged_bits(anchor, name):
    folder = merge.ARTIFACTS / name
    receipt = folder / "fusion.json"
    manifest = read_json(receipt)
    verify(merge.LOCK, manifest["lock_sha256"])
    projected = set(manifest["per_tensor"])
    untouched = set(anchor.mapping) - projected
    if len(projected) != 224 or len(untouched) != 131:
        raise ValueError(f"unexpected fixed or edited inventory for {name}")
    for shard, checksum in manifest["shards"].items():
        verify(folder / shard, checksum)
        with (
            safe_open(anchor.path / shard, framework="pt", device="cpu") as old,
            safe_open(folder / shard, framework="pt", device="cpu") as new,
        ):
            keys = old.keys()
            if keys != new.keys():
                raise ValueError(f"unexpected tensor keys in {name}/{shard}")
            for key in keys:
                a, b = old.get_slice(key), new.get_slice(key)
                if a.get_shape() != b.get_shape() or (a.get_dtype(), b.get_dtype()) != ("BF16", "BF16"):
                    raise ValueError(f"unexpected shape or dtype for {key}")
                if key in untouched and not torch.equal(
                    old.get_tensor(key).view(torch.int16), new.get_tensor(key).view(torch.int16)
                ):
                    raise ValueError(f"the original BF16 bits changed for {key}")
    return {
        "fusion_manifest_sha256": sha(receipt),
        "total_parameters": manifest["total_parameters"],
        "untouched_bitwise_tensors": sorted(untouched),
        "projected_keys": len(projected),
    }


def midpoints(anchor, donor, base, stored_a, stored_b, dose):
    counts = {
        "parameters": stored_a.numel(),
        "exact_a_midpoints": 0,
        "different_bf16_outputs": 0,
        "differences_on_a_midpoints": 0,
    }
    for first in range(0, stored_a.numel(), CHUNK):
        window = slice(first, first + CHUNK)
        a, b = stored_a[window], stored_b[window]
        ideal = anchor[window].float() + dose * (donor[window].float() - base[window].float())
        if not torch.equal(ideal.to(a.dtype).view(torch.int16), a.view(torch.int16)):
            raise ValueError("arm A does not reproduce nearest BF16 rounding")
        toward = torch.where(ideal > a.float(), torch.inf, -torch.inf).to(a.dtype)
        neighbor = torch.nextafter(a, toward)
        midpoint = ideal == 0.5 * (a.float() + neighbor.float())
        changed = a.view(torch.int16) != b.view(torch.int16)
        counts["exact_a_midpoints"] += int(midpoint.sum())
        counts["different_bf16_outputs"] += int(changed.sum())
        counts["differences_on_a_midpoints"] += int((midpoint & changed).sum())
    return counts


def main():
    config = read_json(merge.PLAN)
    merge.freeze(config)
    anchor, donor, base = (
        Weights(pilot.MODELS / config["sources"][k][0]) for k in ("anchor", "donor", "base")
    )
    facts = {name: unchanged_bits(anchor, name) for name in config["arms"]}
    write_json(REPORTS / "math_code_axis_merge_tensor_audit.json", facts)
    a, b = (Weights(merge.ARTIFACTS / name) for name in config["arms"])
    counts = {}
    for key in SAMPLE:
        tensors = [source.tensor(key, "cpu").flatten() for source in (anchor, donor, base, a, b)]
        counts[key] = midpoints(*tensors, config["dose"])
    write_json(REPORTS / "math_code_axis_merge_midpoint_audit.json", counts)
    print(counts, flush=True)


if __name__ == "__main__":
    main()
