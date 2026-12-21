"""Compare the actual OLMo Code and Math weight increments against one fixed base."""

import argparse
import json
import math
import time
from contextlib import ExitStack
from pathlib import Path

import torch
from safetensors import safe_open

from drydistill.eval_run import save
from drydistill.single_export import file_hash

MODELS = {"base": "olmo-base", "code": "olmo-code", "math31": "olmo-math31", "math_old": "olmo-math"}
PROJECTIONS = {
    "q": ("self_attn.q_proj", 1), "k": ("self_attn.k_proj", 1),
    "v": ("self_attn.v_proj", 1), "o": ("self_attn.o_proj", 0),
    "gate": ("mlp.gate_proj", 1), "up": ("mlp.up_proj", 1), "down": ("mlp.down_proj", 0),
}
QUANTILES = (0.05, 0.25, 0.5, 0.75, 0.95)
SCOPES = {
    "all": range(32), "first_eight": range(8), "last_eight": range(24, 32),
    "first_layer": range(1), "last_layer": range(31, 32),
}


def verified_checkpoint(folder, stack):
    config_path, source_path = folder / "config.json", folder / "source.json"
    config, source = (json.loads(path.read_text()) for path in (config_path, source_path))
    if config["model_type"] != "olmo3" or config["num_hidden_layers"] != 32:
        raise ValueError(f"Expected the native 32-layer OLMo 3 family: {folder}")
    index = folder / "model.safetensors.index.json"
    weight_map = json.loads(index.read_text())["weight_map"]
    declared = {entry["path"]: entry for entry in source["entries"] if entry["path"].endswith(".safetensors")}
    files, hashes = {}, {}
    for name in sorted(set(weight_map.values())):
        entry = declared[name]
        file = folder / name
        expected = entry["lfs"]["oid"].removeprefix("sha256:")
        if file.stat().st_size != entry["size"] or file_hash(file) != expected:
            raise ValueError(f"Checkpoint shard does not match its pinned source: {file}")
        files[name] = stack.enter_context(safe_open(file, framework="pt"))
        hashes[name] = expected
    names = set()
    for reader in files.values():
        names.update(reader.keys())
    if names != set(weight_map):
        raise ValueError(f"Weight index and safetensors keys disagree: {folder}")
    return {key: files[shard] for key, shard in weight_map.items()}, {
        "path": str(folder), "repo": source["repo"], "revision": source["revision"],
        "config_sha256": file_hash(config_path), "source_sha256": file_hash(source_path),
        "index_sha256": file_hash(index), "verified_weights_sha256": hashes,
    }


def squared_norm(matrix, reduce_dim):
    return matrix.square().sum(dim=reduce_dim, dtype=torch.float32)


def paired_axes(base, code, math_delta, reduce_dim):
    return torch.stack((
        squared_norm(base, reduce_dim),
        squared_norm(code, reduce_dim),
        squared_norm(math_delta, reduce_dim),
        (code * math_delta).sum(dim=reduce_dim, dtype=torch.float32),
    )).cpu()


def measure_projection(readers, key, reduce_dim, device):
    original = readers["base"][key].get_tensor(key)
    base = original.to(device=device, dtype=torch.float32)
    deltas = {}
    for role in ("code", "math31", "math_old"):
        updated = readers[role][key].get_tensor(key)
        if updated.shape != original.shape or updated.dtype != original.dtype or updated.ndim != 2:
            raise ValueError(f"Projection storage differs at {role}/{key}")
        deltas[role] = updated.to(device=device, dtype=torch.float32) - base
    return {role: paired_axes(base, deltas["code"], deltas[role], reduce_dim)
            for role in ("math31", "math_old")}


def summarize(values):
    _, code_sq, math_sq, dot = values
    if not torch.isfinite(values).all().item():
        raise ValueError("Encountered a nonfinite projection statistic")
    defined = (code_sq > 0) & (math_sq > 0)
    if not defined.any():
        raise ValueError("No nonzero delta pair in this group")
    cosines = (dot[defined] / (code_sq[defined].sqrt() * math_sq[defined].sqrt())).clamp(-1, 1)
    projected_sq = math_sq[defined] * cosines.square()
    negative = dot[defined] < 0
    base_sum, code_sum, math_sum, dot_sum = values.double().sum(dim=1).tolist()
    projected_sum = projected_sq.double().sum().item()
    negative_projected_sum = projected_sq[negative].double().sum().item()
    quantiles = torch.tensor(QUANTILES)
    return {
        "axes": int(dot.numel()),
        "nonzero_axis_pairs": int(defined.sum()),
        "zero_code_axes": int((code_sq == 0).sum()),
        "zero_math_axes": int((math_sq == 0).sum()),
        "code_delta_axis_norm_quantiles": torch.quantile(code_sq.sqrt(), quantiles).tolist(),
        "math_delta_axis_norm_quantiles": torch.quantile(math_sq.sqrt(), quantiles).tolist(),
        "axis_cosine_quantiles": torch.quantile(cosines, quantiles).tolist(),
        "negative_axis_fraction": negative.double().mean().item(),
        "base_frobenius_norm": math.sqrt(base_sum),
        "code_delta_frobenius_norm": math.sqrt(code_sum),
        "math_delta_frobenius_norm": math.sqrt(math_sum),
        "code_delta_to_base_norm_ratio": math.sqrt(code_sum / base_sum),
        "math_delta_to_base_norm_ratio": math.sqrt(math_sum / base_sum),
        "math_delta_to_code_norm_ratio": math.sqrt(math_sum / code_sum),
        "flattened_delta_cosine": dot_sum / math.sqrt(code_sum * math_sum),
        "math_energy_removed_by_axis_code_projection_fraction": projected_sum / math_sum,
        "math_energy_removed_on_negative_axes_fraction": negative_projected_sum / math_sum,
    }


@torch.inference_mode()
def run(args):
    start = time.perf_counter()
    device = torch.device(args.device)
    with ExitStack() as stack:
        readers, sources = {}, {}
        for role, directory in MODELS.items():
            readers[role], sources[role] = verified_checkpoint(args.models / directory, stack)
            print("verified", role, sources[role]["revision"], flush=True)
        if device.type == "cuda":
            torch.cuda.set_device(device)
            torch.cuda.reset_peak_memory_stats(device)
        per_layer = {}
        for layer in SCOPES["all"]:
            row = {}
            for name, (path, dim) in PROJECTIONS.items():
                row[name] = measure_projection(readers, f"model.layers.{layer}.{path}.weight", dim, device)
            per_layer[layer] = row
            print("layer", layer, flush=True)

    per_projection = {}
    for label, layers in SCOPES.items():
        per_projection[label] = {
            name: {role: summarize(torch.cat([per_layer[layer][projection][role]
                                             for layer in layers for projection in names], dim=1))
                   for role in ("math31", "math_old")}
            for name, names in [(name, (name,)) for name in PROJECTIONS] + [("joint", tuple(PROJECTIONS))]
        }
    result = {
        "sources": sources,
        "script_sha256": file_hash(Path(__file__)),
        "device": str(device),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "torch": torch.__version__,
        "delta_dtype": "float32",
        "quantile_probabilities": QUANTILES,
        "projection_axes": {name: "row" if dim == 1 else "column" for name, (_, dim) in PROJECTIONS.items()},
        "scope_layers": {name: list(layers) for name, layers in SCOPES.items()},
        "by_projection": per_projection,
        "by_layer": {str(layer): {proj: {role: summarize(values) for role, values in stats.items()}
                                 for proj, stats in projections.items()} for layer, projections in per_layer.items()},
        "weight_matrices_per_model": len(per_layer) * len(PROJECTIONS),
        "peak_gpu_allocated_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0,
        "wall_seconds": time.perf_counter() - start,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save(args.output, result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, default=Path("data/models"))
    parser.add_argument("--device", default="cuda:7")
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args())
