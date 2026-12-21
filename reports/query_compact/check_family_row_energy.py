"""Compare the Q/K low-gain row energies on two pinned OLMo checkpoints."""

import argparse
import json
from pathlib import Path
from statistics import median

import torch

from drydistill.eval_data import sha256
from scripts.score_sharded_olmo_qk import TensorShards, source_index, verify_payload

CUTOFF = 1e-6
SOURCES = {
    "OLMo 2 7B": ("allenai/OLMo-2-1124-7B", "7df9a82518afdecae4e8c026b27adccc8c1f0032"),
    "OLMo 3 32B": ("allenai/Olmo-3-1125-32B", "c2b61dae89a1ad10e4ad5653d0e46b590902607b"),
}


def side_energy(shards, prefix):
    gain = shards.weight(f"{prefix}_norm.weight").float()
    weight = shards.weight(f"{prefix}_proj.weight").float()
    remove = gain.abs() < CUTOFF
    energy = weight.square().sum(-1, dtype=torch.float64)
    weighted_energy = energy * gain.double().square()
    return {
        "low_gain_rows": int(remove.sum()),
        "projection_rows": gain.numel(),
        "row_share": int(remove.sum()) / gain.numel(),
        "energy_share": float(energy[remove].sum() / energy.sum()),
        "gain_weighted_energy_share": float(weighted_energy[remove].sum() / weighted_energy.sum()),
    }


@torch.inference_mode()
def run(source):
    metadata_path = source / "source.json"
    metadata = json.loads(metadata_path.read_text())
    pinned = (metadata["repo"], metadata["revision"])
    if pinned not in SOURCES.values():
        raise ValueError("Expected one of the two fixed official sources")
    config = json.loads((source / "config.json").read_text())
    index = source_index(source)
    weights = {
        row["path"]: {"sha256": row["lfs"]["oid"], "bytes": row["size"]}
        for row in metadata["entries"]
        if row["path"].endswith(".safetensors")
    }
    if set(index.values()) != set(weights):
        raise ValueError("Official weight manifest differs from the source index")
    verify_payload(source, weights)
    layers = []
    with TensorShards(source, index) as shards:
        for i in range(config["num_hidden_layers"]):
            prefix = f"model.layers.{i}.self_attn."
            layers.append(
                {"layer": i + 1, **{side: side_energy(shards, prefix + side) for side in ("q", "k")}}
            )
    metrics = ("row_share", "energy_share", "gain_weighted_energy_share")
    summary = {}
    for side in ("q", "k"):
        summary[side] = {}
        for metric in metrics:
            values = [row[side][metric] for row in layers]
            summary[side][metric] = {"min": min(values), "median": median(values), "max": max(values)}
    return {
        "repository": pinned[0],
        "revision": pinned[1],
        "source_sha256": sha256(metadata_path),
        "gain_cutoff": CUTOFF,
        "layers": layers,
        "layer_summary": summary,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args.source), indent=2) + "\n")
