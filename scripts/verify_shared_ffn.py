"""Check channel index alignment between pinned, identically tokenized checkpoints."""

import argparse
import hashlib
import json
import statistics
from pathlib import Path

import torch
import torch.nn.functional as F
from ffn_width_budgets import dimensions
from safetensors import safe_open


def verify(source, target, seed):
    tokenizer = hashlib.sha256((source / "tokenizer.json").read_bytes()).hexdigest()
    if tokenizer != hashlib.sha256((target / "tokenizer.json").read_bytes()).hexdigest():
        raise ValueError("checkpoint tokenizers are different")
    hidden, width, layers, parameters = dimensions(source)
    if (hidden, width, layers, parameters) != dimensions(target):
        raise ValueError("checkpoint FFN shapes or independent parameter counts differ")
    provenance = [json.loads((p / "source.json").read_text()) for p in (source, target)]
    generator = torch.Generator(device="cpu").manual_seed(seed)
    rows = []
    with (
        safe_open(source / "model.safetensors", framework="pt", device="cpu") as a,
        safe_open(target / "model.safetensors", framework="pt", device="cpu") as b,
    ):
        for layer in range(layers):
            permutation = torch.randperm(width, generator=generator)
            for name in ("gate", "up", "down"):
                key = f"model.layers.{layer}.mlp.{name}_proj.weight"
                x, y = a.get_tensor(key).float(), b.get_tensor(key).float()
                if name == "down":
                    x, y = x.T, y.T
                rows.append(
                    {
                        "layer": layer,
                        "projection": name,
                        "aligned_cosine_median": F.cosine_similarity(x, y, dim=1).median().item(),
                        "shuffled_cosine_median": F.cosine_similarity(x, y[permutation], dim=1)
                        .median()
                        .item(),
                        "relative_delta": ((y - x).norm() / x.norm()).item(),
                    }
                )
    return {
        "source": {k: provenance[0][k] for k in ("repo", "revision")},
        "target": {k: provenance[1][k] for k in ("repo", "revision")},
        "tokenizer_sha256": tokenizer,
        "parameters_per_checkpoint": parameters,
        "shuffle_seed": seed,
        "across_layer_and_projection": {
            name: {
                "median": statistics.median(r[name] for r in rows),
                "min": min(r[name] for r in rows),
                "max": max(r[name] for r in rows),
            }
            for name in ("aligned_cosine_median", "shuffled_cosine_median", "relative_delta")
        },
        "layers_zero_based": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261218)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = verify(args.source, args.target, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["across_layer_and_projection"], indent=2))


if __name__ == "__main__":
    main()
