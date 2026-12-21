"""Measure aligned weight and task-vector tails with paired, fixed coordinate samples."""

from collections import defaultdict
import hashlib
from pathlib import Path

import numpy as np

from scripts import audit_olmo3_think_full_geometry as audit


REPORT = audit.REPORT
PERIOD = 1021
SAMPLE_SEEDS = ("weight-tail-a", "weight-tail-b")
STAT_KEYS = ("base", "think", "math31", "code31")
QUANTILES = (0.50, 0.90, 0.99, 0.999)
PROJECTION_TYPES = (
    "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj",
)


def group(name):
    if name == "lm_head.weight":
        return "output_head"
    if name == "model.embed_tokens.weight":
        return "embedding"
    module = name.split(".")[-2]
    return module if module in PROJECTION_TYPES else None


def decode(words):
    return (words.astype(np.uint32) << 16).view(np.float32)


def concentration(values, largest=0.01):
    magnitude = np.abs(values)
    count = max(1, round(len(magnitude) * largest))
    edge = len(magnitude) - count
    tail = np.partition(magnitude, edge)[edge:]
    energy = np.square(magnitude, dtype=np.float64).sum()
    return {
        "count": len(magnitude), "rms": float(np.sqrt(energy / len(magnitude))),
        "fraction_zero": float(np.mean(magnitude == 0)),
        "abs_quantiles": dict(zip(map(str, QUANTILES), np.quantile(magnitude, QUANTILES).tolist(), strict=True)),
        "top1percent_energy": float(np.square(tail, dtype=np.float64).sum() / energy),
    }


def measure(members):
    values = {key: np.concatenate([m[key] for m in members]) for key in STAT_KEYS}
    base = values["base"]
    base_threshold = np.quantile(np.abs(base), 0.90)
    base_tail = np.abs(base) >= base_threshold
    changes = {key: v - base for key, v in values.items() if key != "base"}
    return {
        "weights": {key: concentration(v) for key, v in values.items()},
        "update": {
            key: {**concentration(d),
                  "energy_on_top_decile_of_base_abs_weights":
                      float(np.square(d[base_tail], dtype=np.float64).sum() /
                            np.square(d, dtype=np.float64).sum()),
                  "nonzero_fraction_on_base_top_decile": float(np.mean(d[base_tail] != 0)),
                  "nonzero_fraction_on_other_base_weights": float(np.mean(d[~base_tail] != 0))}
            for key, d in changes.items()
        },
        "base_top_decile_realized_fraction": float(base_tail.mean()),
    }


def main():
    protocol = REPORT / "protocol.json"
    receipt = REPORT / "verified_shards.json"
    plan, shards = map(audit.read, (protocol, receipt))
    if shards["protocol_sha256"] != audit.sha(protocol):
        raise ValueError("Incompatible full-geometry source receipt")
    signatures = {}
    for filename, declaration in plan["expected_complete_shards"].items():
        path = Path(filename)
        signature = audit.source_signature(path)
        if signature[2] != declaration["bytes"] or audit.sha(path) != shards["files"][filename]["sha256"]:
            raise ValueError(f"Checkpoint shard differs from the verified source: {path}")
        signatures[path] = signature
    indexes = {key: audit.file_index(audit.CHECKPOINTS[key]) for key in STAT_KEYS}
    tensors = audit.open_numpy(indexes)
    excluded = list(map(int, plan["token_ids_with_different_text"]))
    distributions = {}
    for seed in SAMPLE_SEEDS:
        samples = defaultdict(list)
        for name in plan["expected_tensor_names"]:
            component = group(name)
            if component is None:
                continue
            words, shape = tensors["base"][name]
            phase = int.from_bytes(hashlib.sha256(f"{seed}/{name}".encode()).digest()[:8], "little") % PERIOD
            points = np.arange(phase, len(words), PERIOD)
            if name in audit.VOCAB_TENSORS:
                points = points[~np.isin(points // shape[-1], excluded)]
            samples[component].append({key: decode(tensors[key][name][0][points]) for key in STAT_KEYS})
        families = {
            "attention": [m for c in PROJECTION_TYPES[:4] for m in samples[c]],
            "ffn": [m for c in PROJECTION_TYPES[4:] for m in samples[c]],
            "main_linear": [m for c in PROJECTION_TYPES for m in samples[c]],
        }
        distributions[seed] = {key: measure(members) for key, members in (samples | families).items()}
        print(seed, distributions[seed]["main_linear"]["weights"]["base"]["count"], flush=True)
    if any(audit.source_signature(path) != signature for path, signature in signatures.items()):
        raise ValueError("At least one shard changed during the sampling run")
    audit.save(REPORT / "distribution_samples.json",
               {"method": {"stride": PERIOD, "quantiles": QUANTILES,
                           "sample_phase": "SHA-256 of fixed sample seed and tensor name",
                           "input_weight_scope": "Native BF16 linear projection values, embeddings and readout; "
                                                 "normalization weights and renamed token rows excluded."},
                "source_sha256": {"geometry_protocol": audit.sha(protocol), "geometry_shard_receipt": audit.sha(receipt),
                                  "script": audit.sha(__file__)},
                "samples": distributions})


if __name__ == "__main__":
    main()
