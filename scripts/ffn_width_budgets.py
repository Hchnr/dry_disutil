"""Derive aligned uniform and total FFN widths from a pinned dense checkpoint."""

import argparse
import json
import math
from fractions import Fraction
from pathlib import Path

from safetensors import safe_open


def dimensions(checkpoint):
    cfg = json.loads((checkpoint / "config.json").read_text())
    index = checkpoint / "model.safetensors.index.json"
    if index.exists():
        filenames = set(json.loads(index.read_text())["weight_map"].values())
    else:
        filenames = {"model.safetensors"}
    shapes = {}
    for name in sorted(filenames):
        with safe_open(checkpoint / name, framework="pt", device="cpu") as f:
            tensor_keys = f.keys()
            for key in tensor_keys:
                if key in shapes:
                    raise ValueError(f"duplicate checkpoint key {key}")
                shapes[key] = f.get_slice(key).get_shape()
    hidden, width, layers = (cfg[k] for k in ("hidden_size", "intermediate_size", "num_hidden_layers"))
    if cfg.get("tie_word_embeddings") and "lm_head.weight" in shapes:
        raise ValueError("tied head duplicated in the checkpoint; verify its independent parameter count")
    for i in range(layers):
        for proj, shape in (("gate", [width, hidden]), ("up", [width, hidden]), ("down", [hidden, width])):
            name = f"model.layers.{i}.mlp.{proj}_proj"
            if shapes.get(name + ".weight") != shape or name + ".bias" in shapes:
                raise ValueError(f"expected bias-free dense SwiGLU projection: {name}")
    return hidden, width, layers, sum(math.prod(shape) for shape in shapes.values())


def budgets(hidden, width, layers, parameters, alignment, target):
    units = Fraction(parameters, 3 * hidden * alignment) * target
    if width % alignment:
        raise ValueError(f"teacher width {width} must be divisible by {alignment}")

    def estimate(removed_units):
        removed_width = removed_units * alignment
        total_width = width * layers - removed_width
        removed_parameters = removed_width * hidden * 3
        return {
            "total_ffn_width": total_width,
            "mean_ffn_width": total_width / layers,
            "student_parameters": parameters - removed_parameters,
            "removed_fraction": removed_parameters / parameters,
        }

    return {
        "target": float(target),
        "alignment": alignment,
        "uniform_nearest": estimate(round(units / layers) * layers),
        "uniform_at_least": estimate(math.ceil(units / layers) * layers),
        "variable_nearest": estimate(round(units)),
        "variable_at_least": estimate(math.ceil(units)),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    hidden, width, layers, parameters = dimensions(args.checkpoint)
    source = json.loads((args.checkpoint / "source.json").read_text())
    result = {
        "repo": source["repo"],
        "revision": source["revision"],
        "weight_sha256": {
            e["path"]: e["lfs"]["oid"] for e in source["entries"] if e["path"].endswith(".safetensors")
        },
        "teacher_parameters": parameters,
        "hidden_size": hidden,
        "teacher_ffn_width": width,
        "layers": layers,
        "parameters_per_layer_ffn_channel": hidden * 3,
        "budgets": [
            budgets(hidden, width, layers, parameters, step, target)
            for target in (Fraction(1, 20), Fraction(1, 10))
            for step in (128, 256)
        ],
    }
    content = json.dumps(result, indent=2, ensure_ascii=False) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(content)
    print(content, end="")


if __name__ == "__main__":
    main()
