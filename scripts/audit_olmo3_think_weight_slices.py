"""Measure predeclared public checkpoint delta slices while full Think files transfer."""

import hashlib
import json
import struct
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from scripts import fetch_models as fetch
from scripts import eval_olmo3_think_complementarity as run
from scripts.ifeval_run import sha, verify, write_json

LOCK = run.REPORT / "weight_slice_protocol.json"
SHAPES = ("self_attn.q_proj", "self_attn.o_proj", "mlp.down_proj")
LAYERS = (3, 16, 31)
WIDTH = 16
BASE = Path("data/models/olmo-base")


def freeze(p):
    if LOCK.exists():
        plan = run.read(LOCK)
        for path, digest in plan["pins"].items():
            verify(Path(path), digest)
        return plan
    names = [f"model.layers.{layer}.{name}.weight" for layer in LAYERS for name in SHAPES]
    indexes = {r: run.read(path / "model.safetensors.index.json")["weight_map"]
               for r, path in (run.PATHS | {"base": BASE}).items()}
    plan = {"pins": {str(f): sha(f) for f in (Path(__file__), run.LOCK, BASE / "source.json",
             *(d / "model.safetensors.index.json" for d in (run.PATHS | {"base": BASE}).values()))},
            "starts": {n: int.from_bytes(run.hash_key(n)[:4], "little") % (4096 - WIDTH + 1) for n in names},
            "width": WIDTH, "names": names, "shards": {r: {n: m[n] for n in names} for r, m in indexes.items()},
            "think": p["models"]["think"],
            "scope": "Nine contiguous output-row blocks at fixed hashed offsets; no task result read. Public HTTPS Range bytes are whole-shard-unverified until all three official downloaded SHA256s match; never extrapolate to exact whole-model directions or quality."}
    write_json(LOCK, plan)
    return plan


def header(read):
    prefix = read(0, 131072)
    n = struct.unpack("<Q", prefix[:8])[0]
    if n > 131064:
        raise ValueError("Unexpected header larger than the fixed request")
    return n + 8, json.loads(prefix[8:n + 8])


def slice_weight(read, offset, header, name, first):
    info = header[name]
    rows, cols = info["shape"]
    offsets = info["data_offsets"]
    if info["dtype"] != "BF16" or rows < first + WIDTH or offsets[1] - offsets[0] != rows * cols * 2:
        raise ValueError(f"The official tensor does not match its registered slice: {name}")
    start = offset + offsets[0] + first * cols * 2
    data = read(start, WIDTH * cols * 2)
    if len(data) != WIDTH * cols * 2:
        raise ValueError("Truncated weight tensor slice")
    words = np.frombuffer(data, dtype="<u2").astype(np.uint32) << 16
    return words.view(np.float32).astype(np.float64), start, len(data)


def reader(dir, shard, role, plan):
    path = dir / shard
    if role == "think" and not path.is_file():
        source = run.read(Path(plan["think"]["receipt"]))
        url = f"{fetch.HUB}/{source['repo']}/resolve/{source['revision']}/{shard}"
        return lambda start, n: fetch.fetch(url, start, start + n - 1), "repository_range_pending_full_sha"

    def local(start, n):
        with path.open("rb") as stream:
            stream.seek(start)
            return stream.read(n)

    return local, "local_storage"


def measure(role, folder, plan):
    vectors, receipts = {}, {}
    banks = {}
    for name in plan["names"]:
        shard = plan["shards"][role][name]
        if shard not in banks:
            access, mode = reader(folder, shard, role, plan)
            banks[shard] = (access, mode, *header(access))
        access, mode, start, structure = banks[shard]
        values, offset, n = slice_weight(access, start, structure, name, plan["starts"][name])
        vectors[name] = values
        receipts[name] = {"shard": shard, "byte_offset": offset, "bytes": n, "mode": mode,
                          "float32_slice_sha256": hashlib.sha256(values.astype("<f4").tobytes()).hexdigest()}
    return vectors, receipts


def compare(deltas):
    roles = list(deltas)
    norm = {r: float(np.linalg.norm(v)) for r, v in deltas.items()}
    return {"l2": norm, "density": {r: float(np.count_nonzero(v) / v.size) for r, v in deltas.items()},
            "cosine": {f"{a}/{b}": float(np.dot(deltas[a], deltas[b]) / (norm[a] * norm[b]))
                       for i, a in enumerate(roles) for b in roles[i + 1:]}}


def main():
    p = freeze(run.freeze())
    with ThreadPoolExecutor(4) as workers:
        roles = run.PATHS | {"base": BASE}
        jobs = {role: workers.submit(measure, role, folder, p) for role, folder in roles.items()}
        measured = {r: job.result() for r, job in jobs.items()}
    deltas = {n: {r: measured[r][0][n] - measured["base"][0][n] for r in run.ROLES} for n in p["names"]}
    combined = {r: np.concatenate([group[r] for group in deltas.values()]) for r in run.ROLES}
    info = {"protocol_sha256": sha(LOCK), "range_receipts": {r: m[1] for r, m in measured.items()},
            "per_slice": {n: compare(d) for n, d in deltas.items()}, "concatenated_sample_only": compare(combined),
            "paired_values": len(combined["think"])}
    write_json(run.REPORT / "weight_slice_results.json", info)
    print(info["paired_values"], info["concatenated_sample_only"], flush=True)


if __name__ == "__main__":
    main()
