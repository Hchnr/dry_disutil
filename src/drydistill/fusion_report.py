"""Audit deployed parameter counts, assignments, and local diagnostic errors."""

import argparse
import json
from pathlib import Path

import numpy as np
from safetensors import safe_open

from .fusion_export import METHODS, sha256, write_json
from .fusion_probe import aggregate, METRICS


def audit(folder: Path, check_hash: bool = False) -> dict:
    """Validate the exported model and placement of FFN rows, without loading tensors."""
    record = json.loads((folder / "fusion.json").read_text())
    if check_hash:
        for name, wanted in {**record["shards"], **record["extra_files"]}.items():
            if sha256(folder / name) != wanted:
                raise ValueError(f"checksum failed: {folder / name}")
    cfg = json.loads((folder / "config.json").read_text())
    mapping = json.loads((folder / "model.safetensors.index.json").read_text())["weight_map"]
    w, d = cfg["intermediate_size"], cfg["hidden_size"]
    expected = {"down_proj": [d, w], "up_proj": [w, d], "gate_proj": [w, d]}
    keys, parameters, mlp_count = set(), 0, 0
    for shard in record["shards"]:
        with safe_open(folder / shard, framework="pt") as f:
            for key in f.keys():
                shape = f.get_slice(key).get_shape()
                if mapping.get(key) != shard or key in keys:
                    raise ValueError(f"bad index entry: {key}")
                keys.add(key)
                parameters += int(np.prod(shape))
                if ".mlp." in key and key.endswith(".weight"):
                    if shape != expected[key.split(".")[-2]]:
                        raise ValueError(f"unexpected FFN shape: {key} {shape}")
                    mlp_count += 1
    if (
        keys != set(mapping)
        or parameters != record["total_parameters"]
        or mlp_count != 3 * cfg["num_hidden_layers"]
    ):
        raise ValueError(f"incomplete or inconsistent checkpoint: {folder}")
    result = {
        "parameters": parameters,
        "width": w,
        "bytes": record["total_size"],
        "hashed_all_files": check_hash,
        "sample_tokens": record["sample_tokens"],
        "batch_methods": record["batch_methods"],
        "batch_seconds": record["batch_seconds"],
        "batch_peak_gpu_bytes": record["batch_peak_gpu_bytes"],
        "mapping_and_write_seconds": record["mapping_and_write_seconds"],
        "shared_pair_scoring_seconds": record["shared_pair_scoring_seconds"],
        "threshold_seconds": record.get("threshold_seconds", 0.0),
    }
    layers = [r for r in record["layers"] if "assigned_cost_sum" in r]
    if layers:
        totals = {
            k: sum(r[k] for r in layers)
            for k in (
                "groups",
                "width",
                "dropped",
                "doubled",
                "single_math",
                "single_code",
                "zero_slot_cost_sum",
                "one_slot_cost_sum",
                "assigned_cost_sum",
            )
        }
        if totals["width"] != totals["single_math"] + totals["single_code"] + 2 * totals["doubled"]:
            raise ValueError("slot budget does not agree with assignment")
        result["allocation"] = {
            **totals,
            "layers_with_doubles": sum(r["doubled"] > 0 for r in layers),
            "median_of_layer_median_pair_corr": float(
                np.median([r["pair_correlation_median"] for r in layers])
            ),
            "sum_local_proxy_gain_vs_pair": 1
            - totals["assigned_cost_sum"] / max(1e-60, totals["one_slot_cost_sum"]),
        }
    return result


def diagnostic_report(results: Path, names, seed=20261217, replicates=2000):
    """Bootstrap at document level; keep layers and both teacher inputs paired."""
    methods = {}
    reference = None
    for name in names:
        sidecar = results / f"{name}_probe.npz"
        if not sidecar.exists():
            continue
        with np.load(sidecar, allow_pickle=False) as data:
            if tuple(data["metrics"]) != METRICS:
                raise ValueError("energy columns disagree with the current probe definition")
            key = tuple(tuple(data[k]) for k in ("ids", "domains", "splits", "input_teachers"))
            if reference and key != reference:
                raise ValueError("probes, splits or input teacher order disagree")
            reference = key
            methods[name] = data["energies"].sum(axis=(0, 1))
    if not methods:
        return {}
    _, domains, splits, _ = reference
    rng = np.random.default_rng(seed)
    output = {}
    domains, splits = np.asarray(domains), np.asarray(splits)
    masks = {"all": np.ones(len(splits), dtype=bool)}
    for field in (splits, domains):
        masks.update({k: field == k for k in sorted(set(field))})
    for subset, mask in masks.items():
        draws = []
        for key in sorted(set(zip(domains[mask], splits[mask]))):
            ids = np.flatnonzero((domains == key[0]) & (splits == key[1]))
            draws.append(rng.choice(ids, size=(replicates, len(ids))))
        draws = np.concatenate(draws, axis=1)
        table = {}
        samples = {}
        for method, energies in methods.items():
            table[method] = aggregate(energies[mask])
            totals = energies[draws].sum(axis=1)
            samples[method] = np.sqrt(totals[:, ::2] / np.maximum(totals[:, 1::2], 1e-35))
        if "allocate" in samples:
            for method in samples:
                delta = samples["allocate"] - samples[method]
                for i, metric in enumerate(METRICS):
                    table[method][f"allocate_minus_method_{metric}"] = {
                        "estimate": table["allocate"][metric] - table[method][metric],
                        "ci95": np.quantile(delta[:, i], [0.025, 0.975]).tolist(),
                    }
        output[subset] = table
    return output


def summarize(cfg, check_hash=False):
    out = Path(cfg["results"])
    targets = {
        k: Path(cfg["output"]) / k
        for k in sorted(METHODS)
        if (Path(cfg["output"]) / k / "fusion.json").is_file()
    }
    if not targets:
        raise ValueError("no finished fusion exports")
    metrics = {k: audit(path, check_hash) for k, path in targets.items()}
    info = {
        "models": metrics,
        "relative_l2": diagnostic_report(out, metrics),
        "diagnostic_interval": "paired document bootstrap, stratified by domain and split; all layers and both teacher inputs held together, 2000 draws",
        "interpretation": "lower relative L2 is better; no diagnostic is an end-task score",
    }
    write_json(out / "summary.json", info)
    return info


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/fusion.json"))
    parser.add_argument("--check-hash", action="store_true")
    args = parser.parse_args()
    report = summarize(json.loads(args.config.read_text()), args.check_hash)
    print("audited", ", ".join(report["models"]))
