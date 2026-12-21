"""Compare frozen physical plane selections using a shared CPU-only weight proxy."""

from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
from pathlib import Path

import numpy as np
import torch

from drydistill.query_compact import read_weights
from scripts import select_olmo31_tail5098_delta_planes as static
from scripts.ifeval_run import sha, verify, write_json

SOURCE = static.source.REPORT / "plane_exchange"
REPORT = static.source.REPORT / "plane_exchange_comparison"
RESULT = REPORT / "comparison.json"
READ, DOSE = static.READ, static.DOSE
ARMS = ("teacher_delta", "action", "kl")


def load_masks(plan, cfg):
    exchange_path = SOURCE / "exchanges.json"
    exchange = READ(exchange_path)
    active_receipt_path = SOURCE / "checkpoints.json"
    active_receipt = READ(active_receipt_path)
    verify(exchange_path, active_receipt["exchanges_sha256"])
    verify(SOURCE / "protocol.json", active_receipt["protocol_sha256"])
    verify(SOURCE / "selection_protocol.json", exchange["selection_protocol_sha256"])
    static_receipt_path = static.REPORT / "checkpoints.json"
    static_receipt = READ(static_receipt_path)
    verify(static.MASK, static_receipt["selection_sha256"])
    verify(static.REPORT / "construction.json", static_receipt["protocol_sha256"])
    weights = READ(static.MASK)
    verify(static.LOCK, weights["protocol_sha256"])
    raw = exchange["exchanges"]
    rows = {
        "teacher_delta": [
            (r["layer"], r["head"], r["restore_plane"], r["drop_plane"]) for r in weights["swaps"]
        ],
        "action": [(r["layer"], r["head"], r["restore"], r["evict"]) for r in raw["tail_qk_action_exchange"]],
        "kl": [(r["layer"], r["head"], r["restore"], r["evict"]) for r in raw["tail_qk_kl_exchange"]],
    }
    receipt_names = dict(
        zip(ARMS, (static.ROLE, "tail_qk_action_exchange", "tail_qk_kl_exchange"), strict=True)
    )
    files = (
        Path(__file__),
        Path(static.__file__),
        static.LOCK,
        static.MASK,
        static_receipt_path,
        active_receipt_path,
        exchange_path,
        SOURCE / "selection_protocol.json",
    )
    pins = {str(p): sha(p) for p in files}
    for arm, swaps in rows.items():
        if len(swaps) != DOSE or len({r[:2] for r in swaps}) != DOSE:
            raise ValueError(f"Expected exactly one swap in each of 256 layer/head positions for {arm}")
        source = static_receipt if arm == "teacher_delta" else active_receipt
        live = source["models"][receipt_names[arm]]
        config_path = Path(live["path"]) / "config.json"
        verify(config_path, live["metadata"]["config.json"])
        pins[str(config_path)] = sha(config_path)
        live_cfg = READ(config_path)
        if (
            live["parameters"] != plan["parameters"]
            or live["metadata"]["tokenizer.json"] != plan["source_compact"]["metadata"]["tokenizer.json"]
            or live_cfg["intermediate_sizes"] != cfg["intermediate_sizes"]
        ):
            raise ValueError(f"Physical budget or scope changed for {arm}")
        for key in static.KEYS.values():
            for i, (old, new) in enumerate(zip(cfg[key], live_cfg[key], strict=True)):
                keep = set(old["keep"])
                for layer, head, restore, drop in swaps:
                    if layer != i:
                        continue
                    add = {head * 128 + restore, head * 128 + restore + 64}
                    remove = {head * 128 + drop, head * 128 + drop + 64}
                    if (
                        add & keep
                        or not remove <= keep
                        or not 0 <= min(restore, drop) <= max(restore, drop) < 64
                    ):
                        raise ValueError(f"Unexpected full-plane support: {arm}/{key}/{i}")
                    keep = (keep - remove) | add
                if new != old | {"keep": sorted(keep)}:
                    raise ValueError(f"Physical mask disagrees with frozen exchanges: {arm}/{key}/{i}")
    return rows, pins, weights


def overlap(rows):
    sets = {
        arm: {
            "layer_heads": {(a, b) for a, b, _, _ in swaps},
            "restored_planes": {(a, b, c) for a, b, c, _ in swaps},
            "evicted_planes": {(a, b, d) for a, b, _, d in swaps},
            "complete_swaps": set(swaps),
        }
        for arm, swaps in rows.items()
    }
    comparisons = {}
    for a, b in combinations(ARMS, 2):
        values = {}
        for key in sets[a]:
            x, y = sets[a][key], sets[b][key]
            count = len(x & y)
            values[key] = {"overlap": count, "jaccard": count / len(x | y)}
        comparisons[f"{a}_vs_{b}"] = values
    common = {key: len(set.intersection(*(sets[arm][key] for arm in ARMS))) for key in sets[ARMS[0]]}
    return comparisons, common


@torch.inference_mode()
def energies(plan, rows):
    base, math = plan["base_dense"], plan["math_dense"]
    verify_files = [(x["path"], x["sha256"]) for x in base["files"].values()]
    verify_files += [(Path(math["path"]) / key, value) for key, value in math["shards"].items()]
    with ThreadPoolExecutor(max_workers=6) as pool:
        jobs = [pool.submit(verify, path, digest) for path, digest in verify_files]
        for job in jobs:
            job.result()
    old, new = (read_weights(Path(d["path"])) for d in (base, math))
    pairs = defaultdict(set)
    for swaps in rows.values():
        for i, h, a, b in swaps:
            pairs[i].update(((h, a), (h, b)))
    out = {}
    for i, all_planes in sorted(pairs.items()):
        entries = sorted(all_planes)
        idx = torch.tensor([[h * 128 + p, h * 128 + p + 64] for h, p in entries])
        packed, scale = {}, 1.0
        for side in ("q", "k"):
            s = f"model.layers.{i}.self_attn.{side}"
            w, g = s + "_proj.weight", s + "_norm.weight"
            scale *= float(new[w].float().square().sum())
            packed[side] = [d[w][idx].double() * d[g][idx, None].double() for d in (new, old)]
        qm, qb = packed["q"]
        km, kb = packed["k"]
        deltas = static.delta_energy(qm, km, qb, kb) / scale
        direct = qm.square().sum((-1, -2)) * km.square().sum((-1, -2)) / (2 * scale)
        for (h, p), delta, math_direct in zip(entries, deltas.tolist(), direct.tolist(), strict=True):
            out[(i, h, p)] = (delta, math_direct)
    return out


def summarize(records, scores):
    out = {}
    for arm, swaps in records.items():
        restored = np.array([scores[(layer, head, a)] for layer, head, a, _ in swaps])
        evicted = np.array([scores[(layer, head, b)] for layer, head, _, b in swaps])
        values = {}
        for i, name in enumerate(("teacher_delta_energy", "direct_math_energy")):
            x, y = restored[:, i], evicted[:, i]
            values[name] = {
                "restored_sum": float(x.sum()),
                "restored_median": float(np.median(x)),
                "evicted_sum": float(y.sum()),
                "evicted_median": float(np.median(y)),
                "paired_net_sum": float((x - y).sum()),
                "paired_delta_median": float(np.median(x - y)),
                "positive_pairs": int((x > y).sum()),
                "restored_over_evicted_sum": float(x.sum() / y.sum()),
            }
        out[arm] = {
            "swaps": len(swaps),
            "nonempty_layers": len({r[0] for r in swaps}),
            "layers": dict(sorted(Counter(r[0] for r in swaps).items())),
            "energy": values,
        }
    return out


def main():
    plan, cfg = static.freeze()
    rows, pins, weights = load_masks(plan, cfg)
    pair, common = overlap(rows)
    print(
        "Physical plane overlap",
        {k: {a: b["overlap"] for a, b in p.items()} for k, p in pair.items()},
        "three-way",
        common,
        flush=True,
    )
    scores = energies(plan, rows)
    for w in weights["swaps"]:
        i, h, a, b = (w[k] for k in ("layer", "head", "restore_plane", "drop_plane"))
        if not np.allclose(
            scores[i, h, a], [w["delta_restore"], w["direct_math_restore"]], rtol=1e-8, atol=1e-25
        ):
            raise ValueError("Common proxy does not reproduce the frozen weight-only restore score")
        if not np.allclose(scores[i, h, b], [w["delta_drop"], w["direct_math_drop"]], rtol=1e-8, atol=1e-25):
            raise ValueError("Common proxy does not reproduce the frozen weight-only evict score")
    report = {
        "pinned": pins,
        "pairs": pair,
        "threeway_overlap": common,
        "values": summarize(rows, scores),
        "distinct_scored_planes": len(scores),
        "scope": "Frozen physical masks only. Full joint Q/K planes, two rows per projection per plane. "
        "Original phase-averaged normalized RMS-gain weighted squared teacher-delta and direct Math3.1 "
        "operators; no trajectory capture, labels, best-case selection or masked-model evaluation.",
    }
    REPORT.mkdir(parents=True, exist_ok=True)
    if RESULT.exists() and READ(RESULT) != report:
        raise ValueError("Immutable post-hoc comparison changed")
    if not RESULT.exists():
        write_json(RESULT, report)
    print(RESULT, sha(RESULT), report["values"], flush=True)


if __name__ == "__main__":
    main()
