"""Check whether near-zero paired Q/K gains appear in independent model families."""

import argparse
import csv
import json
from pathlib import Path

import torch
from recompute_rope_planes import analyze, cached_gains, gains_digest

CHECKPOINTS = {
    "olmo2-1b": ("allenai/OLMo-2-0425-1B", "a1847dff35000b4271fa70afc5db10fd29fedbdf", (16, 16, 16, 128)),
    "olmo2-7b": ("allenai/OLMo-2-1124-7B", "7df9a82518afdecae4e8c026b27adccc8c1f0032", (32, 32, 32, 128)),
    "olmo2-13b": ("allenai/OLMo-2-1124-13B", "3fefddc1bf18a30e1d9b91000271630718f2aa8b", (40, 40, 40, 128)),
    "qwen3-06b": ("Qwen/Qwen3-0.6B", "c1899de289a04d12100db370d81485cdf75e47ca", (28, 16, 8, 128)),
}


def collect(work, output):
    rows, provenance = [], {}
    for name in work:
        repo, revision, shape = CHECKPOINTS[name]
        shared = name.startswith("qwen3")
        weights = cached_gains(output / f"{name}.safetensors", repo, revision, shape, single_shard=shared)
        expanded = weights
        if shared:
            _, qhead, khead, dim = shape
            if any(value.shape != (dim,) for value in weights.values()):
                raise ValueError("Expected one shared gain vector for all attention heads in Qwen3")
            expanded = {key: val.repeat(qhead if "q_norm" in key else khead) for key, val in weights.items()}
        for cutoff in (1e-6, 1e-3):
            _, counts = analyze(expanded, shape, None, cutoff=cutoff)
            rows.extend({"checkpoint": name, "cutoff": cutoff, **item} for item in counts)
            print(name, cutoff, sum(row["joint_planes_after_gqa_expansion"] for row in counts), flush=True)
        norms = {}
        for role in ("q", "k"):
            values = torch.cat([v.float().abs() for k, v in weights.items() if f"{role}_norm" in k])
            norms[role] = [float(x) for x in values.quantile(torch.tensor([0., .01, .5, .99, 1.]))]
        provenance[name] = {"source": f"https://huggingface.co/{repo}/tree/{revision}", "shape": shape,
                            "physical_gain_tensor_sha256": gains_digest(weights),
                            "gain_shared_across_heads": shared, "absolute_gain_percentiles": norms}
    with (output / "rope_family_layers.csv").open("w", newline="", encoding="utf8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    (output / "rope_family_sources.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--models", choices=tuple(CHECKPOINTS), nargs="+", default=list(CHECKPOINTS))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    collect(args.models, args.output)
