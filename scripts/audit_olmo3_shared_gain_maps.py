"""Test exact and approximate transfer of normalization gain maps between 7B teachers."""

from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

from scripts import audit_olmo31_joint_teacher_storage as specialists
from scripts import olmo3_prefix_posterior_transfer as posterior
from scripts.ifeval_run import sha, write_json

REPORT = specialists.REPORT / "shared_gain_maps"
OUT = REPORT / "results.json"


def layout(path, stack):
    index = path / "model.safetensors.index.json"
    if index.exists():
        shards = specialists.source_index(path)
    else:
        source = stack.enter_context(safe_open(path / "model.safetensors", framework="pt", device="cpu"))
        shards = dict.fromkeys(source.keys(), "model.safetensors")
    gains = {name: shard for name, shard in shards.items() if name.endswith("norm.weight")}
    files = {shard: stack.enter_context(safe_open(path / shard, framework="pt", device="cpu"))
             for shard in set(gains.values())}
    return {name: files[shard].get_tensor(name) for name, shard in gains.items()}


def raw_bits(weight):
    if weight.ndim != 1 or weight.dtype != torch.bfloat16 or not weight.isfinite().all():
        raise ValueError("Expected a finite one-dimensional BF16 gain")
    return weight.view(torch.int16).numpy().view(np.uint16)


def floats(bits):
    return torch.from_numpy(bits.view(np.int16).copy()).view(torch.bfloat16).float().numpy().astype(np.float64)


def packed_roundtrip(addresses, width):
    offsets = np.arange(width, dtype=np.int64)
    bits = (addresses.astype(np.int64)[:, None] >> offsets) & 1
    payload = np.packbits(bits.ravel(), bitorder="little").tobytes()
    restored = np.unpackbits(np.frombuffer(payload, dtype=np.uint8), bitorder="little", count=bits.size)
    return payload, restored.reshape(bits.shape).astype(np.int64) @ (1 << offsets)


def exact_exceptions(reference, dst, position_width):
    overrides = np.flatnonzero(reference != dst)
    addresses, decoded = packed_roundtrip(overrides, position_width)
    values = dst[overrides].tobytes()
    reference[decoded] = np.frombuffer(values, dtype=np.uint16)
    if not np.array_equal(reference, dst):
        raise ValueError("Gain exceptions did not reconstruct the target")
    return len(addresses) + len(values), len(overrides)


def codec_sizes(src, dst, classes, source_values):
    count = len(src)
    position_width = max(1, (count - 1).bit_length())
    class_width = max(1, (len(source_values) - 1).bit_length())
    target, reverse = np.unique(dst, return_inverse=True)
    target_width = max(1, (len(target) - 1).bit_length())
    addresses, restored = packed_roundtrip(reverse, target_width)
    if not np.array_equal(target[restored], dst):
        raise ValueError("Standalone gain codebook did not decode exactly")

    pairs, frequencies = np.unique((classes.astype(np.int64) << 16) | dst, return_counts=True)
    groups = pairs >> 16
    modes = np.lexsort((pairs & 0xffff, -frequencies, groups))
    sorted_groups = groups[modes]
    first = np.r_[True, sorted_groups[1:] != sorted_groups[:-1]]
    table = (pairs[modes[first]] & 0xffff).astype(np.uint16)
    if len(table) != len(source_values):
        raise ValueError("Shared coordinate map omitted a source bucket")

    plain, _ = exact_exceptions(src.copy(), dst, position_width)
    full_exceptions, full_count = exact_exceptions(table[classes], dst, position_width)
    full_table = table.nbytes + full_exceptions

    old_matches = np.bincount(classes, weights=(src == dst), minlength=len(source_values))
    gained_matches = frequencies[modes[first]] - old_matches
    update = np.flatnonzero(
        (gained_matches * (position_width + 16) > class_width + 16) & (table != source_values)
    )
    class_addresses, restored_classes = packed_roundtrip(update, class_width)
    new_values = table[update].tobytes()
    sparse_table = source_values.copy()
    sparse_table[restored_classes] = np.frombuffer(new_values, dtype=np.uint16)
    sparse_exceptions, sparse_count = exact_exceptions(sparse_table[classes], dst, position_width)
    sparse = len(class_addresses) + len(new_values) + sparse_exceptions

    independent = min(dst.nbytes, len(addresses) + target.nbytes)
    return {"raw_target_bytes": dst.nbytes, "independent_bytes": independent,
            "coordinate_patch_bytes": plain, "full_table_patch_bytes": full_table,
            "sparse_table_patch_bytes": sparse, "sparse_table_updates": len(update),
            "full_table_exceptions": full_count, "sparse_table_exceptions": sparse_count,
            "best_payload_bytes": min(independent, plain, full_table, sparse),
            "positions": count, "reuse_map_wins": min(full_table, sparse) < min(independent, plain)}


def held_prediction(a, b, classes, class_count, rng):
    assign = rng.permutation(len(a))
    fit, held = np.split(assign, [len(a) // 2])
    drift = b - a
    counts = np.bincount(classes[fit], minlength=class_count)
    totals = np.bincount(classes[fit], weights=drift[fit], minlength=class_count)
    class_delta = np.zeros_like(totals)
    np.divide(totals, counts, out=class_delta, where=counts > 0)
    visible = counts[classes[held]] > 0
    baseline_rows = np.column_stack([np.ones(len(a)), a])
    affine = np.linalg.lstsq(baseline_rows[fit], drift[fit], rcond=None)[0]
    class_prediction = torch.from_numpy(a[held] + class_delta[classes[held]]).bfloat16().float().numpy()
    affine_prediction = torch.from_numpy(a[held] + baseline_rows[held] @ affine).bfloat16().float().numpy()
    return {
        "held_positions": len(held), "held_covered": int(visible.sum()),
        "held_drift_energy": float(np.square(drift[held]).sum()),
        "held_unseen_drift_energy": float(np.square(drift[held][~visible]).sum()),
        "held_codebook_error": float(np.square(class_prediction - b[held]).sum()),
        "held_affine_error": float(np.square(affine_prediction - b[held]).sum()),
    }


def compare(source, target, rng):
    src, dst = raw_bits(source), raw_bits(target)
    if src.shape != dst.shape:
        raise ValueError("The transfer candidates have different physical dimensions")
    source_values, classes = np.unique(src, return_inverse=True)
    sizes = codec_sizes(src, dst, classes, source_values)
    a, b = floats(src), floats(dst)
    counts = np.bincount(classes)
    drift = b - a
    shared_shift = np.bincount(classes, weights=drift) / counts
    approximation = torch.from_numpy(a + shared_shift[classes]).bfloat16().float().numpy()
    unseen_counterpart = drift[rng.permutation(len(drift))]
    shuffled_shift = np.bincount(classes, weights=unseen_counterpart) / counts
    centered = drift - drift.mean()
    null = unseen_counterpart - unseen_counterpart.mean()
    singletons = counts[classes] == 1
    rare = counts[classes] <= 4
    singleton_budget = int(singletons.sum())
    largest_magnitude = np.argsort(-np.abs(a), kind="stable")[:singleton_budget]
    return {
        **sizes, **held_prediction(a, b, classes, len(source_values), rng),
        "source_distinct": len(source_values),
        "coordinate_exact": int(np.count_nonzero(src == dst)),
        "drift_energy": float(np.dot(drift, drift)),
        "singleton_positions": singleton_budget,
        "singleton_drift_energy": float(np.square(drift[singletons]).sum()),
        "magnitude_equal_budget_drift_energy": float(np.square(drift[largest_magnitude]).sum()),
        "rare_at_most_four_positions": int(rare.sum()),
        "rare_at_most_four_drift_energy": float(np.square(drift[rare]).sum()),
        "rounded_error_energy": float(np.square(approximation - b).sum()),
        "centered_drift_energy": float(np.dot(centered, centered)),
        "centered_drift_error": float(np.square(drift - shared_shift[classes]).sum()),
        "shuffled_centered_energy": float(np.dot(null, null)),
        "shuffled_centered_error": float(np.square(unseen_counterpart - shuffled_shift[classes]).sum()),
    }


def aggregate(rows):
    summary = {}
    for r in rows:
        for k, v in r.items():
            summary[k] = summary.get(k, 0) + v
    summary["vectors"] = len(rows)
    return summary


def run():
    torch.set_num_threads(2)
    prior = posterior.freeze()["sources"]
    pairs = (
        ("code31_to_math31", *specialists.FOLDERS),
        ("math31_to_code31", *specialists.FOLDERS[::-1]),
        ("anchor_to_think", Path(prior["anchor"]["path"]), Path(prior["think"]["path"])),
        ("think_to_anchor", Path(prior["think"]["path"]), Path(prior["anchor"]["path"])),
    )
    rng = np.random.default_rng(13002067)
    results = {}
    for label, anchor, donor in pairs:
        with ExitStack() as stack:
            maps = [layout(path, stack) for path in (anchor, donor)]
            if maps[0].keys() != maps[1].keys():
                raise ValueError("The same-family weight indices disagree")
            rows = {name: compare(maps[0][name], maps[1][name], rng) for name in sorted(maps[0])}
        groups = defaultdict(list)
        for name, row in rows.items():
            groups[name.rsplit(".", 2)[-2]].append(row)
        results[label] = {
            "paths": [str(anchor), str(donor)], "all": aggregate(list(rows.values())),
            "modules": {name: aggregate(values) for name, values in groups.items()},
            "vectors": rows,
        }
        print(label, results[label]["all"], flush=True)
    REPORT.mkdir(parents=True, exist_ok=True)
    write_json(OUT, {
        "source_protocol_sha256": sha(posterior.LOCK),
        "specialist_weight_audit_sha256": sha(specialists.REPORT / "storage.json"),
        "script_sha256": sha(Path(__file__)),
        "scope": "Read only normalization gains. Compare independent encoding and exact per-coordinate updates "
                 "against sharing the source vector's codebook map. Exact codebook variants either replace every "
                 "value or update classes whose replacement cost is smaller than the saved override bits. "
                 "Both store remaining per-coordinate exceptions. Every path is reconstructed in memory; "
                 "payload bytes exclude manifest and per-vector tags. The approximate fit uses BF16 rounded "
                 "means. Its held-coordinate test fits half the positions only and compares a two-scalar "
                 "affine adjustment at equal BF16 output precision. A separate in-sample shuffled control "
                 "permutes the delta coordinates within each vector. No model forward.",
        "pairs": results,
    })


if __name__ == "__main__":
    run()
