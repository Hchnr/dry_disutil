"""Describe the selected FFN channels in the original FP32 weight matrices."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from report_query_frontier import save
from safetensors import safe_open


def audit(path):
    plan = json.loads(path.read_text())
    base, candidate = (Path(plan[field]) for field in ("base", "candidate"))
    layers = json.loads((candidate / "mapping.json").read_text())["layers"]
    rows = []
    with safe_open(base / "model.safetensors", framework="pt", device="cpu") as model:
        for layer in layers:
            index = layer["layer"] - 1
            prefix = f"model.layers.{index}.mlp."
            removed = torch.tensor(layer["removed"])
            norms = {}
            row = {"layer": index + 1, "removed": len(removed), "folds": len(layer["folds"]),
                   "proxy_removed_fraction": layer["removed_risk"] / layer["importance_total"],
                   "proxy_recovered_fraction_of_removed": layer["recovered_risk"] / layer["removed_risk"]}
            for name, axis in (("gate", 1), ("up", 1), ("down", 0)):
                tensor = model.get_tensor(prefix + name + "_proj.weight")
                norms[name] = tensor.norm(dim=axis).square()
                weak = norms[name].argsort(stable=True)[:len(removed)]
                row[f"{name}_removed_squared_norm_fraction"] = float(norms[name][removed].sum() / norms[name].sum())
                row[f"{name}_removed_median_norm_over_all"] = float(
                    (norms[name][removed].median() / norms[name].median()).sqrt()
                )
                row[f"{name}_raw_weak_overlap"] = int(torch.isin(weak, removed).sum())
            combined = sum(norms.values()).argsort(stable=True)[:len(removed)]
            row["combined_raw_weak_overlap"] = int(torch.isin(combined, removed).sum())
            coefficients = np.abs([scale for _, _, scale in layer["folds"]])
            row["median_abs_fold_coefficient"] = float(np.median(coefficients)) if len(coefficients) else 0
            rows.append(row)
    save(path.parent / "weight_statistics.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    audit(parser.parse_args().plan)
