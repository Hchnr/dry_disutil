"""Compute exact-coordinate full-weight OLMo task-vector geometry on CPU."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import hashlib
import itertools
import json
import math
from pathlib import Path
import re
import struct
from time import monotonic

import numpy as np


PARENT = Path("reports/delta_geometry/olmo3_think_complementarity")
REPORT = PARENT / "full_weight_geometry"
CHECKPOINTS = {
    "base": Path("data/models/olmo-base"),
    "think": Path("/tmp/dry_disutil_20261218/olmo3_think_complementarity/model"),
    "math31": Path("data/models/olmo-math31"),
    "code31": Path("data/models/olmo-code31"),
}
ROLES = ("think", "math31", "code31")
PAIRS = tuple(itertools.combinations(ROLES, 2))
PAIR_NAMES = tuple(f"{a}/{b}" for a, b in PAIRS)
VOCAB_TENSORS = ("model.embed_tokens.weight", "lm_head.weight")
CONFIG_AXES = ("model_type", "num_hidden_layers", "hidden_size", "intermediate_size", "num_attention_heads",
               "num_key_value_heads", "vocab_size", "rope_theta", "rope_scaling", "layer_types",
               "sliding_window", "max_position_embeddings", "tie_word_embeddings")
CHUNK = 1 << 20


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save(path, data):
    stage = path.with_suffix(".creating")
    stage.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    stage.replace(path)


def source_signature(path):
    meta = path.stat()
    return (meta.st_dev, meta.st_ino, meta.st_size, meta.st_mtime_ns, meta.st_ctime_ns)


def verify_shard(inventory):
    role, path, declared = inventory
    before = source_signature(path)
    exact = sha(path)
    if exact != declared["lfs"]["oid"].removeprefix("sha256:") or before[2] != declared["size"]:
        raise ValueError(f"Official shard checksum or size mismatch for {path}")
    if source_signature(path) != before:
        raise ValueError(f"Source changed during checksum verification {path}")
    print("Verified all bytes", role, path.name, before[2], exact, flush=True)
    return role, path, exact, before


def file_index(folder):
    path = folder / "model.safetensors.index.json"
    return read(path)["weight_map"]


def canonical_vocab(tokenizer):
    model = tokenizer["model"]
    if model["type"] != "BPE" or len(set(model["vocab"].values())) != len(model["vocab"]):
        raise ValueError("Unexpected tokenizer vocabulary representation")
    indexed = {idx: token for token, idx in model["vocab"].items()}
    for entry in tokenizer["added_tokens"]:
        if indexed[entry["id"]] != entry["content"]:
            raise ValueError("An added token overrides the model ID text")
    return indexed


def freeze():
    slice_lock = PARENT / "weight_slice_protocol.json"
    slice_receipt = PARENT / "weight_slice_local_readback.json"
    slice_results = PARENT / "weight_slice_results.json"
    s = read(slice_lock)
    r = read(slice_receipt)
    official = Path(s["think"]["receipt"])
    if (r["protocol_sha256"] != sha(slice_lock) or not r["full_checkpoint"]
            or r["remote_receipt_sha256"] != sha(slice_results)):
        raise ValueError("The existing fully verified Think receipt is inconsistent")
    configs, indexes, tokenizers, sources = {}, {}, {}, {}
    files = {Path(__file__), slice_lock, slice_receipt, slice_results, official}
    inventory = []
    for role, folder in CHECKPOINTS.items():
        metadata = {name: folder / f"{name}.json" for name in ("config", "source", "tokenizer", "model.safetensors.index")}
        files.update(metadata.values())
        configs[role], sources[role], tokenizers[role] = (read(metadata[k]) for k in ("config", "source", "tokenizer"))
        indexes[role] = file_index(folder)
        declared = {entry["path"]: entry for entry in sources[role]["entries"] if entry["path"].endswith(".safetensors")}
        if set(declared) != set(indexes[role].values()):
            raise ValueError(f"Mismatch between source shards and local weight index for {role}")
        inventory.extend((role, folder / filename, declared[filename]) for filename in sorted(declared))
    if sources["think"] != read(official) or s["think"]["revision"] != sources["think"]["revision"]:
        raise ValueError("Local Think provenance differs from the official receipt")
    if r["shard_sha256"] != {path.name: metadata["lfs"]["oid"] for role, path, metadata in inventory if role == "think"}:
        raise ValueError("Official Think shard list differs from existing full SHA receipt")
    index_keys = set(indexes["base"])
    axes = {k: configs["base"].get(k) for k in CONFIG_AXES}
    if any(set(indexes[role]) != index_keys or any(configs[role].get(k) != v for k, v in axes.items()) for role in ROLES):
        raise ValueError("One model is not in the same named coordinate system")
    vocabs = {role: canonical_vocab(tok) for role, tok in tokenizers.items()}
    if any(set(v) != set(vocabs["base"]) for v in vocabs.values()):
        raise ValueError("Token ID axes are different sizes")
    lexical_exclusions = {
        i: {role: v[i] for role, v in vocabs.items()}
        for i in sorted(vocabs["base"]) if any(v[i] != vocabs["base"][i] for v in vocabs.values())
    }
    plan = {
        "source_sha256": {str(file): sha(file) for file in sorted(files)},
        "official_models": {role: {"repo": source["repo"], "revision": source["revision"],
                                   "path": str(CHECKPOINTS[role])} for role, source in sources.items()},
        "expected_complete_shards": {str(path): {"role": role, "bytes": item["size"],
                                                 "sha256": item["lfs"]["oid"]}
                                     for role, path, item in inventory},
        "shared_config_axes": axes, "expected_tensor_names": sorted(index_keys),
        "token_ids_with_different_text": {str(i): records for i, records in lexical_exclusions.items()},
        "tokenizer_bpe_merge_sequence_equal": all(tok["model"]["merges"] == tokenizers["base"]["model"]["merges"]
                                                     for tok in tokenizers.values()),
        "dtype": "Decode actual BF16 words on CPU, subtract exactly represented FP64 weights, "
                 "sum FP64 chunk scalar products and pool using math.fsum.",
        "scope": "Full checkpoint coordinate geometry against the same local OLMo3 base. Walk every indexed "
                 "tensor, report full physical coordinates and for vocabulary rows a shared-token-text version. "
                 "No model forward, dataset, labels, scoring, training or checkpoint generation.",
    }
    lock = REPORT / "protocol.json"
    if lock.exists() and read(lock) != plan:
        raise ValueError("The sealed full-weight geometry protocol changed")
    if not lock.exists():
        save(lock, plan)
    return plan, indexes, inventory


def shard_header(path):
    with path.open("rb") as stream:
        size = struct.unpack("<Q", stream.read(8))[0]
        header = json.loads(stream.read(size))
    tensor_data = {}
    capacity = path.stat().st_size - (size + 8)
    for name, item in header.items():
        if name == "__metadata__":
            continue
        left, right = item["data_offsets"]
        if (item["dtype"] != "BF16" or math.prod(item["shape"]) * 2 != right-left
                or left % 2 or not 0 <= left <= right <= capacity):
            raise ValueError(f"Unexpected BF16 physical tensor {path}/{name}")
        tensor_data[name] = (left//2, right//2, tuple(item["shape"]))
    return size + 8, tensor_data


def open_numpy(indexes):
    tensors, storage = {}, {}
    for role, names in indexes.items():
        folder = CHECKPOINTS[role]
        tables = {}
        tensors[role] = {}
        for filename in sorted(set(names.values())):
            path = folder / filename
            header_size, table = shard_header(path)
            expected = {n for n, f in names.items() if f == filename}
            if set(table) != expected:
                raise ValueError(f"Tensor name mismatch in {path}")
            storage[path] = np.memmap(path, mode="r", offset=header_size, dtype="<u2")
            tables[filename] = table
        for name, shard in names.items():
            begin, end, shape = tables[shard][name]
            tensors[role][name] = (storage[folder / shard][begin:end], shape)
    return tensors


@dataclass
class Geometry:
    count: int
    base: float
    squares: list
    dots: list
    changed: list
    jointly_changed: list
    same_sign: list

    @classmethod
    def pool(cls, rows):
        return cls(sum(r.count for r in rows), math.fsum(r.base for r in rows),
                   [math.fsum(r.squares[i] for r in rows) for i in range(3)],
                   [math.fsum(r.dots[i] for r in rows) for i in range(3)],
                   [sum(r.changed[i] for r in rows) for i in range(3)],
                   [sum(r.jointly_changed[i] for r in rows) for i in range(3)],
                   [sum(r.same_sign[i] for r in rows) for i in range(3)])

    def summary(self):
        diag = dict(zip(ROLES, self.squares, strict=True))
        dots = dict(zip(PAIR_NAMES, self.dots, strict=True))
        def cosine(a, b):
            scale = math.sqrt(diag[a] * diag[b])
            return dots.get(f"{a}/{b}", dots.get(f"{b}/{a}")) / scale if scale else None
        span = {}
        for role in ROLES:
            a, b = [key for key in ROLES if key != role]
            cross = dots.get(f"{a}/{b}", dots.get(f"{b}/{a}"))
            gram = np.array([[diag[a], cross], [cross, diag[b]]])
            overlaps = np.array([dots.get(f"{role}/{key}", dots.get(f"{key}/{role}")) for key in (a, b)])
            coefficients = np.linalg.pinv(gram, rcond=1e-12, hermitian=True) @ overlaps
            fraction = float(overlaps @ coefficients / diag[role]) if diag[role] else None
            span[role] = {"other_vectors": [a, b], "coefficients": coefficients.tolist(),
                          "explained_squared_fraction": fraction}
        return {
            "coordinates": self.count, "base_frobenius": math.sqrt(self.base), "delta_squared": diag,
            "delta_frobenius": {r: math.sqrt(x) for r, x in diag.items()},
            "delta_over_base_l2": {r: math.sqrt(x / self.base) if self.base else None for r, x in diag.items()},
            "delta_rms": {r: math.sqrt(x / self.count) for r, x in diag.items()},
            "changed_density": {r: n/self.count for r, n in zip(ROLES, self.changed, strict=True)},
            "delta_dot": dots, "delta_cosine": {f"{a}/{b}": cosine(a, b) for a,b in PAIRS},
            "joint_change_density": {key: n/self.count for key,n in zip(PAIR_NAMES, self.jointly_changed, strict=True)},
            "same_sign_if_both_moved": {key: s/n if n else None for key,s,n in
                                       zip(PAIR_NAMES, self.same_sign, self.jointly_changed, strict=True)},
            "one_vector_in_span_of_other_two": span,
        }


def float64(words):
    return (words.astype(np.uint32) << 16).view(np.float32).astype(np.float64)


def stats(pieces):
    native = float64(pieces["base"])
    changes = {role: float64(pieces[role])-native for role in ROLES}
    if not np.isfinite(native).all() or any(not np.isfinite(v).all() for v in changes.values()):
        raise ValueError("Nonfinite physical BF16 value")
    dots = []
    both, same = [], []
    for a, b in PAIRS:
        x, y = changes[a], changes[b]
        active = (x != 0) & (y != 0)
        dots.append(float(np.dot(x, y)))
        both.append(int(np.count_nonzero(active)))
        same.append(int(np.count_nonzero(active & (np.signbit(x) == np.signbit(y)))))
    return Geometry(native.size, float(np.dot(native, native)), [float(np.dot(v, v)) for v in changes.values()],
                    dots, [int(np.count_nonzero(v)) for v in changes.values()], both, same)


def ranges(size, excluded, width):
    boundary = 0
    for i in excluded:
        position = i*width
        if position > boundary:
            yield boundary, position, True
        yield position, position+width, False
        boundary = position+width
    if boundary < size:
        yield boundary, size, True


def one_tensor(name, tensors, excluded_rows):
    axes = {role: tensors[role][name] for role in tensors}
    shape = axes["base"][1]
    if any(s != shape for _, s in axes.values()):
        raise ValueError(f"Checkpoint BF16 dimensions disagree for {name}")
    parts, shared_parts, special_parts = [], [], []
    size = math.prod(shape)
    special = sorted(excluded_rows) if name in VOCAB_TENSORS else []
    for begin, end, is_common in ranges(size, special, shape[-1]):
        for i in range(begin, end, CHUNK):
            j = min(end, i+CHUNK)
            values = stats({role: source[i:j] for role, (source,_) in axes.items()})
            parts.append(values)
            (shared_parts if is_common else special_parts).append(values)
    output = Geometry.pool(parts)
    if output.count != size:
        raise ValueError(f"Not all coordinates measured in {name}")
    return shape, output, Geometry.pool(shared_parts), Geometry.pool(special_parts) if special_parts else None


def grouping(records):
    layers, modules, quarters = defaultdict(list), defaultdict(list), defaultdict(list)
    special = {}
    for name, (shape, whole, shared_rows, differing_rows) in records.items():
        match = re.match(r"model.layers\.(\d+)\.(.*)\.weight$", name)
        layer = int(match.group(1)) if match else None
        module = match.group(2) if match else name.removesuffix(".weight")
        layers[layer if layer is not None else "outside_transformer"].append(shared_rows)
        modules[module].append(shared_rows)
        if layer is not None:
            first = 8*(layer//8)
            quarters[f"layers_{first:02d}_{first+7:02d}"].append(shared_rows)
        if differing_rows is not None:
            special[name] = differing_rows.summary()
    pool = lambda groups: {str(k): Geometry.pool(rows).summary() for k,rows in groups.items()}
    return {"shared_token_rows_pooled_by_layer": pool(layers), "shared_token_rows_pooled_by_module": pool(modules),
            "shared_token_rows_pooled_by_quarter": pool(quarters), "token_text_changed_coordinates": special}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--workers", type=int, default=8, choices=range(1, 9))
    args = cli.parse_args()
    REPORT.mkdir(exist_ok=True)
    start = monotonic()
    plan, indexes, inventory = freeze()
    print("Frozen complete weight protocol", sha(REPORT / "protocol.json"), flush=True)
    with ThreadPoolExecutor(max_workers=min(6, args.workers)) as pool:
        checked = list(pool.map(verify_shard, inventory))
    save(REPORT / "verified_shards.json", {"protocol_sha256": sha(REPORT / "protocol.json"),
         "files": {str(p): {"role": role, "sha256": digest, "bytes": signature[2]}
                   for role, p, digest, signature in checked}, "elapsed_seconds": monotonic()-start})
    print("All twelve checkpoint shards verified. Begin exhaustive CPU reduction.", flush=True)
    tensors = open_numpy(indexes)
    excluded = set(map(int, plan["token_ids_with_different_text"]))
    names = plan["expected_tensor_names"]
    work = {}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        results = pool.map(lambda name: one_tensor(name, tensors, excluded), names)
        for n, (name, value) in enumerate(zip(names, results, strict=True), 1):
            work[name] = value
            if n % 40 == 0 or n == len(names):
                print("Completed tensors", n, "/", len(names), flush=True)
    assert all(source_signature(p) == signature for _, p, _, signature in checked)
    complete = Geometry.pool([row[1] for row in work.values()])
    lexical = Geometry.pool([row[2] for row in work.values()])
    if complete.count != 7_298_011_136 or complete.count-lexical.count != len(excluded)*4096*2:
        raise ValueError("The full physical and common token row totals are inconsistent")
    aggregates = grouping(work)
    aggregates.update({"all_numeric_coordinates": complete.summary(), "common_token_coordinates": lexical.summary()})
    summary = {"protocol_sha256": sha(REPORT / "protocol.json"), "shard_receipt_sha256": sha(REPORT / "verified_shards.json"),
               "total_tensors": len(work), "worker_threads": args.workers, "elapsed_seconds": monotonic()-start, **aggregates}
    save(REPORT / "summary.json", summary)
    details = {name: {"shape": list(shape), "all_numeric_coordinates": total.summary(),
                      "common_token_coordinates": kept.summary() if special else None}
               for name, (shape,total,kept,special) in work.items()}
    save(REPORT / "per_tensor.json", {"protocol_sha256": summary["protocol_sha256"], "tensors": details})
    print(summary["common_token_coordinates"], flush=True)


if __name__ == "__main__":
    main()
