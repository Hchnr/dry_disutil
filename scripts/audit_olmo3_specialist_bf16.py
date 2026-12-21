"""Compare OLMo specialist updates inside the same BF16 spacing bands."""

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path

import numpy as np

from scripts import audit_olmo3_think_full_geometry as geometry
from scripts.audit_olmo3_weight_distribution import PROJECTION_TYPES, decode


REPORT = geometry.REPORT.with_name("specialist_bf16_spacing")
ROLES = ("math31", "code31")
SEEDS = ("spacing-a", "spacing-b")
STRIDE = 1021
MIN_GROUP = 20


def verified_tensors(plan, receipt):
    def verify(item):
        filename, reference = item
        path = Path(filename)
        before = geometry.source_signature(path)
        if before[2] != reference["bytes"] or geometry.sha(path) != receipt["files"][filename]["sha256"]:
            raise ValueError(f"Weight failed verification: {path}")
        if geometry.source_signature(path) != before:
            raise ValueError(f"Weight changed during verification: {path}")
        return path, before

    required = {"base", *ROLES}
    expected = [(key, item) for key, item in plan["expected_complete_shards"].items()
                if item["role"] in required]
    with ThreadPoolExecutor(max_workers=3) as pool:
        checked = dict(pool.map(verify, expected))
    return geometry.open_numpy({role: geometry.file_index(geometry.CHECKPOINTS[role])
                                for role in required}), checked


def count(coordinates, changed):
    return np.bincount(coordinates, weights=changed, minlength=1024).reshape(256, 4)


def measure(name, tensors, seed):
    base = tensors["base"][name][0]
    phase = int.from_bytes(hashlib.sha256(f"{seed}/{name}".encode()).digest()[:8], "little") % STRIDE
    original = base[phase::STRIDE]
    original_abs = original & 0x7fff
    mantissa = original_abs & 127
    exponent = original_abs >> 7
    # The nearest eight representable values on either side are on the same lattice.
    include = (exponent > 0) & (exponent < 255) & (mantissa >= 8) & (mantissa <= 119)
    initial = original[include]
    initial_abs = original_abs[include].astype(np.int32)
    coordinates = (4 * exponent[include] + mantissa[include] // 32).astype(np.int32)
    freq = count(coordinates, None)
    steps = {}
    for role in ROLES:
        final = tensors[role][name][0][phase::STRIDE][include]
        direction = (final & 0x7fff).astype(np.int32) - initial_abs
        sign_matches = ((final ^ initial) & 0x8000) == 0
        # Across signs or an exponent boundary, use real weight movement for the changed flag.
        # Direction of a one-step move is only used when the base lattice is the same.
        steps[role] = (direction, sign_matches, decode(final) != decode(initial))
    changed = {role: count(coordinates, steps[role][2]) for role in ROLES}
    by_role = {}
    lo, hi = freq[:, 0], freq[:, -1]
    comparable = (lo >= MIN_GROUP) & (hi >= MIN_GROUP)
    lo, hi = lo[comparable], hi[comparable]
    balanced = 2.0 * lo * hi / (lo + hi)
    for role, (direction, sign_matches, moved) in steps.items():
        nearest = (np.abs(direction) == 1) & sign_matches
        by_role[role] = {
            "changed": int(moved.sum()),
            "one_step": int(nearest.sum()),
            "steps_towards_zero": int(((direction == -1) & sign_matches).sum()),
            "balanced_pairs_weight": float(balanced.sum()),
            "low_mantissa_changed_weight": float(balanced @ (changed[role][comparable, 0] / lo)),
            "high_mantissa_changed_weight": float(balanced @ (changed[role][comparable, -1] / hi)),
        }
    # Compare with independent changes at the observed marginals in each exact
    # tensor, BF16 exponent and mantissa quartile.
    changed_together = int((steps[ROLES[0]][2] & steps[ROLES[1]][2]).sum())
    expected_together = np.divide(changed[ROLES[0]] * changed[ROLES[1]], freq,
                                  out=np.zeros_like(freq, dtype=float), where=freq > 0).sum()
    return {"coordinates": len(initial), "by_role": by_role, "changed_together": changed_together,
            "expected_together": float(expected_together)}


def pool(rows):
    def values(key, role=None):
        return sum((row["by_role"][role] if role else row)[key] for row in rows)

    total = values("coordinates")
    result = {"coordinates": total, "by_role": {}}
    for role in ROLES:
        moved, nearest = (values(key, role) for key in ("changed", "one_step"))
        weight = values("balanced_pairs_weight", role)
        result["by_role"][role] = {
            "fraction_changed": moved / total,
            "one_step_fraction_among_changed": nearest / moved,
            "towards_zero_among_one_step": values("steps_towards_zero", role) / nearest,
            "balanced_pairs_weight": weight,
            "low_mantissa_changed_rate": values("low_mantissa_changed_weight", role) / weight,
            "high_mantissa_changed_rate": values("high_mantissa_changed_weight", role) / weight,
        }
    result["actual_joint_change_rate"] = values("changed_together") / total
    result["expected_joint_change_rate"] = values("expected_together") / total
    return result


def main():
    source_plan = geometry.REPORT / "protocol.json"
    source_receipt = geometry.REPORT / "verified_shards.json"
    input_plan, receipt = map(geometry.read, (source_plan, source_receipt))
    if receipt["protocol_sha256"] != geometry.sha(source_plan):
        raise ValueError("Full weight receipt does not pin the source protocol")
    lock = REPORT / "protocol.json"
    plan = {
        "source_sha256": {str(p): geometry.sha(p) for p in
                          (Path(__file__), Path(geometry.__file__), source_plan, source_receipt)},
        "seeds": SEEDS,
        "stride": STRIDE,
        "scope": "Q/K/V/O and FFN gate/up/down projection coordinates, all 32 layers; no new data or forward.",
        "bf16": "Base BF16 exponents 1 through 254 and mantissas 8 through 119. Compare low mantissas "
                "8 through 31 to high mantissas 96 through 119 inside the same tensor and exponent. "
                "Require at least 20 coordinates on each side per group and apply harmonic weights.",
        "joint_null": "Independent change indicators inside each tensor, exponent, and mantissa quartile, "
                      "with observed marginal counts fixed.",
    }
    REPORT.mkdir(parents=True, exist_ok=True)
    if lock.exists() and geometry.read(lock) != {**plan, "seeds": list(SEEDS)}:
        raise ValueError("Existing study protocol differs")
    if not lock.exists():
        geometry.save(lock, plan)
    tensors, signatures = verified_tensors(input_plan, receipt)
    names = [name for name in input_plan["expected_tensor_names"]
             if name.split(".")[-2] in PROJECTION_TYPES]
    if len(names) != 32 * len(PROJECTION_TYPES):
        raise ValueError("Expected seven projections in each OLMo layer")
    summary = {}
    for seed in SEEDS:
        by_group, by_layer = defaultdict(list), defaultdict(list)
        raw = {}
        for name in names:
            row = measure(name, tensors, seed)
            by_group[name.split(".")[-2]].append(row)
            by_layer[name.split(".")[2]].append(row)
            raw[name] = row
        summary[seed] = {
            "full": pool(list(raw.values())),
            "by_projection": {group: pool(rows) for group, rows in by_group.items()},
            "by_layer": {layer: pool(rows) for layer, rows in by_layer.items()},
            "per_tensor_counts": raw,
        }
        print(seed, summary[seed]["full"], flush=True)
    if any(geometry.source_signature(path) != value for path, value in signatures.items()):
        raise ValueError("Checkpoint changed during the audit")
    geometry.save(REPORT / "results.json", {"protocol_sha256": geometry.sha(lock), "samples": summary})


if __name__ == "__main__":
    main()
