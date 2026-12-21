"""Measure the storage and rank costs of retaining both complete BF16 specialists."""

import argparse
from collections import defaultdict
import fcntl
from pathlib import Path

import numpy as np
import torch

from drydistill.eval_data import sha256
from drydistill.eval_run import save
from scripts.score_sharded_olmo_qk import TensorShards, source_index
from scripts.ifeval_run import verify
from scripts.math_code_readiness import read_json

ROOT = Path("/tmp/dry_disutil_20261218")
FOLDERS = (Path("data/models/olmo-code31"), Path("data/models/olmo-math31"))
REPORT = Path("reports/delta_geometry/olmo31_joint_teacher_storage")
SPAN = 65535
LAYERS = (0, 7, 15, 23, 31)
RANKS = (16, 64, 128)
PROJECTIONS = {
    "self_attn": ("q_proj", "k_proj", "v_proj", "o_proj"),
    "mlp": ("gate_proj", "up_proj", "down_proj"),
}


def ordered_bits(tensor):
    if tensor.dtype != torch.bfloat16:
        raise ValueError("This audit expects actual BF16 source weights")
    bits = tensor.view(torch.int16).numpy().view(np.uint16).astype(np.int32)
    return np.where(bits >= 32768, 65535 - bits, 32768 + bits)


def histogram(code, math):
    bins = np.zeros(2 * SPAN + 1, dtype=np.int64)
    for a, b in zip(code.reshape(-1).split(2**21), math.reshape(-1).split(2**21), strict=True):
        delta = ordered_bits(b) - ordered_bits(a)
        bins += np.bincount(delta + SPAN, minlength=len(bins))
    return bins


def summarize(counts):
    count = int(counts.sum())
    observed = counts[counts > 0]
    entropy = float(np.dot(observed, np.log2(count) - np.log2(observed)))
    return {"parameters": count, "exact_equal": int(counts[SPAN]),
            "within_one_step": int(counts[SPAN - 1:SPAN + 2].sum()),
            "within_four_steps": int(counts[SPAN - 4:SPAN + 5].sum()),
            "within_sixteen_steps": int(counts[SPAN - 16:SPAN + 17].sum()),
            "empirical_zero_order_bits_per_value": entropy / count,
            "empirical_zero_order_bytes": entropy / 8}


@torch.inference_mode()
def measure_rank(base, expert, device):
    delta = expert.to(device, torch.float32) - base.to(device, torch.float32)
    energy = float(delta.square().sum())
    if energy == 0:
        return {"squared_delta_norm": 0.0, "rank_energy_fraction": {str(r): 1.0 for r in RANKS}}
    _, s, _ = torch.svd_lowrank(delta, q=max(RANKS) + 32, niter=3)
    cumulative = s.square().cumsum(0)
    return {"squared_delta_norm": energy, "rank_energy_fraction": {
        str(r): float(cumulative[r - 1]) / energy for r in RANKS}}


def run(device):
    sources = []
    for folder in FOLDERS:
        src = read_json(folder / "source.json")
        entries = {item["path"]: item["lfs"]["oid"] for item in src["entries"] if item["path"].endswith(".safetensors")}
        indexes = folder / "model.safetensors.index.json"
        if set(source_index(folder).values()) != entries.keys():
            raise ValueError("The teacher index and pinned source do not match")
        for path, digest in entries.items():
            verify(folder / path, digest)
        sources.append({"repo": src["repo"], "revision": src["revision"],
                        "index_sha256": sha256(indexes), "checkpoint_shards": entries})
    indices = [source_index(path) for path in FOLDERS]
    if indices[0].keys() != indices[1].keys():
        raise ValueError("The two specialist parameter layouts differ")
    staged = {f"model.layers.{i}.{group}.{kind}.weight" for i in LAYERS
              for group, kinds in PROJECTIONS.items() for kind in kinds}
    if not staged <= indices[0].keys():
        raise ValueError("The frozen submatrix sample is absent")
    group_bins = defaultdict(lambda: np.zeros(2 * SPAN + 1, dtype=np.int64))
    records, spectra = {}, {}
    torch.manual_seed(62020261)
    torch.set_float32_matmul_precision("highest")
    with TensorShards(FOLDERS[0], indices[0]) as code, TensorShards(FOLDERS[1], indices[1]) as math:
        for key in sorted(indices[0]):
            a, b = code.weight(key), math.weight(key)
            if a.shape != b.shape:
                raise ValueError(f"Different physical shapes at {key}")
            stats = histogram(a, b)
            kind = key.split(".")[-2]
            group_bins[kind] += stats
            records[key] = summarize(stats)
            if key in staged:
                spectra[key] = measure_rank(a, b, device)
                print(key, "rank 128 fraction", spectra[key]["rank_energy_fraction"]["128"], flush=True)
    pooled = summarize(sum(group_bins.values()))
    per_tensor = sum(row["empirical_zero_order_bytes"] for row in records.values())
    save(REPORT / "storage.json", {"sources": sources, "code_sha256": sha256(Path(__file__)),
         "pooled": pooled, "per_tensor_zero_order_bytes_sum": per_tensor,
         "by_kind": {group: summarize(counts) for group, counts in group_bins.items()},
         "by_tensor": records, "sampled_delta_spectra": spectra, "randomized_svd_seed": 62020261,
         "scope": "Histogram over all actual BF16 parameter pairs, plus randomized spectral probes. "
                  "Zero-order Shannon lengths omit metadata and are not demonstrated codec sizes or a "
                  "bound on context-sensitive encoding. No teacher prompts, activations, or evaluation labels."})
    print(pooled, "sum of per-tensor zero-order bytes", per_tensor, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--device", default="cuda:6")
    args = cli.parse_args()
    device = torch.device(args.device)
    REPORT.mkdir(parents=True, exist_ok=True)
    with (ROOT / f"cuda{device.index}.lease").open("r+") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        torch.cuda.set_device(device)
        run(device)
