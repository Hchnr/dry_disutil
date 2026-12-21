"""Select disjoint, exact-budget full RoPE swaps from same-axis teacher weight deltas."""

import argparse
import fcntl
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from drydistill.query_compact import read_weights
from scripts import export_olmo31_math31_tail5098 as source
from scripts.ifeval_run import sha, verify, write_json

REPORT = source.REPORT / "qk_teacher_delta_planes"
WORK = source.WORK / REPORT.name
LOCK = REPORT / "protocol.json"
MASK = REPORT / "selection.json"
ROLE = "margin_math31_tail5098_teacher_delta_planes"
COUNT = source.maps.COUNT
DOSE = 256
READ = source.READ
PARENT_SHA = "a4daface8a6ddd9a2f3d05c049f45ff0e1c73cac264fe09062e85e319c1cd886"
HEAD_SHA = "7d8791c8a0cd01c9c263b42a1f5188a01fa3d05c69de20c36d97e3a3ee3a4646"
KEYS = dict(zip(("q", "k"), source.maps.SIDES, strict=True))


def freeze():
    verify(source.RECEIPT, PARENT_SHA)
    receipt = READ(source.RECEIPT)
    verify(source.LOCK, receipt["protocol_sha256"])
    verify(source.maps.MASK, receipt["canonical_masks_sha256"])
    construction = READ(source.LOCK)
    target = construction["dense_math_parent"]
    compact = receipt["models"][source.MARGIN]
    qlock = READ(source.maps.QUALITY)
    base = qlock["model_paths"]["teacher"]
    base_meta = qlock["frozen_files"]["teacher"]
    base_config = READ(Path(base) / "config.json")
    config_path = Path(compact["path"]) / "config.json"
    config = READ(config_path)
    original = READ(construction["base_mask_config"])
    verify(config_path, compact["metadata"]["config.json"])
    if (
        compact["parameters"] != COUNT
        or compact["full_head_sha256"] != HEAD_SHA
        or not compact["native_cpu_reload"]
        or target["parameters"] != source.maps.DENSE
        or any(config[key] != original[key] for key in (*KEYS.values(), "intermediate_sizes"))
        or any(
            config.get(key) != base_config.get(key)
            for key in (
                "num_hidden_layers",
                "num_attention_heads",
                "num_key_value_heads",
                "hidden_size",
                "head_dim",
            )
        )
        or config.get("head_dim", config["hidden_size"] // config["num_attention_heads"]) != 128
        or config["num_attention_heads"] != 32
        or config["num_key_value_heads"] != 32
        or config["num_hidden_layers"] != 32
        or source.native.model_record(compact)
        != {key: compact[key] for key in ("path", "shards", "parameters", "metadata")}
        or base_meta["tokenizer.json"]["sha256"] != compact["metadata"]["tokenizer.json"]
    ):
        raise ValueError("Physical parent, fixed canonical maps or same-family RoPE axes changed")
    files = (
        Path(__file__),
        source.LOCK,
        source.RECEIPT,
        source.maps.QUALITY,
        source.maps.MASK,
        config_path,
        Path(construction["base_mask_config"]),
        Path("src/drydistill/query_compact.py"),
    )
    fixed = {
        "pins": {str(f): sha(f) for f in files},
        "source_compact": compact,
        "math_dense": target,
        "base_dense": {"path": base, "files": base_meta},
        "parameters": COUNT,
        "head_sha256": HEAD_SHA,
        "rms_seed": construction["compensation_seed"],
        "dose_full_plane_swaps": DOSE,
        "construction_tokens": 0,
        "forward_calls": 0,
        "backward_calls": 0,
        "ordered_rope_halves": 2,
        "effective_head_width": 128,
        "scope": (
            "Use same-index dense Base and Math3.1 projection rows scaled by their own RMS gains. "
            "For each plane score the phase-average of squared differences of the two 2x2-rotated bilinear "
            "operators, normalized by the Math3.1 layer's raw Q/K energy product. Within each layer and head, "
            "swap one plane where all four rows were discarded with one where all four rows were retained. "
            "Require greater restored differential energy and restored direct Math3.1 energy at least as high "
            "as the deleted plane. Rank each head's best objective and take exactly 256 with lexicographic ties. "
            "Stays within each head, preserves every layer/side/rank/FFN budget, and uses no evaluation data."
        ),
    }
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
    with (WORK / "freeze.lease").open("a") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX)
        if LOCK.exists() and READ(LOCK) != fixed:
            raise ValueError("The immutable teacher-delta selection contract changed")
        if not LOCK.exists():
            write_json(LOCK, fixed)
    return fixed, config


def projected_planes(weights, gains, heads):
    weighted = weights.double() * gains.double()[:, None]
    return weighted.reshape(heads, 2, -1, weights.shape[-1]).transpose(1, 2).contiguous()


def norm2(operators, peers):
    x = operators @ operators.mT
    y = peers @ peers.mT
    return (x * y).sum(dim=(-1, -2))


def delta_energy(qm, km, qb, kb):
    # Difference of bilinear maps is dQ^T R K_math + Q_base^T R dK.
    # Evaluate cosine and sine parts using only 4x4 Gram matrices.
    q = torch.cat((qm - qb, qb), dim=-2)
    k = torch.cat((km, km - kb), dim=-2)
    rotate = k[..., (1, 0, 3, 2), :] * k.new_tensor((-1, 1, -1, 1))[:, None]
    return ((norm2(q, k) + norm2(q, rotate)) * 0.5).clamp_min(0.0)


def choose_head(layer, head, q_keep, k_keep, delta, total):
    fully_kept = q_keep.all(0) & k_keep.all(0)
    fully_dropped = (~q_keep).all(0) & (~k_keep).all(0)
    restore = np.flatnonzero(fully_dropped)
    sacrifice = np.flatnonzero(fully_kept)
    if not len(restore) or not len(sacrifice):
        return None
    objectives = delta[restore, None] - delta[sacrifice]
    usable = (objectives > 0) & (total[restore, None] >= total[sacrifice])
    if not usable.any():
        return None
    i, j = np.unravel_index(np.where(usable, objectives, -np.inf).argmax(), objectives.shape)
    a, b = int(restore[i]), int(sacrifice[j])
    return {
        "layer": layer,
        "head": head,
        "restore_plane": a,
        "drop_plane": b,
        "normalized_delta_gain": float(objectives[i, j]),
        "delta_restore": float(delta[a]),
        "delta_drop": float(delta[b]),
        "direct_math_restore": float(total[a]),
        "direct_math_drop": float(total[b]),
    }


@torch.inference_mode()
def select(plan, config):
    base = plan["base_dense"]
    source_dense = plan["math_dense"]
    files = [(v["path"], v["sha256"]) for v in base["files"].values()]
    files += [(Path(source_dense["path"]) / k, v) for k, v in source_dense["shards"].items()]
    with ThreadPoolExecutor(max_workers=6) as pool:
        futures = [pool.submit(verify, p, h) for p, h in files]
        for future in futures:
            future.result()
    root_base, root_math = (Path(x["path"]) for x in (base, source_dense))
    ancestor, teacher = read_weights(root_base), read_weights(root_math)
    heads, width = config["num_attention_heads"], config["hidden_size"]
    layers = config["num_hidden_layers"]
    pieces = plan["effective_head_width"] // plan["ordered_rope_halves"]
    choices = []
    for i in range(layers):
        normalized, measures, keeps = 1.0, {}, {}
        for label, key in KEYS.items():
            stem = f"model.layers.{i}.self_attn.{label}"
            w, g = (stem + part for part in ("_proj.weight", "_norm.weight"))
            if (
                teacher[w].dtype != torch.bfloat16
                or ancestor[w].dtype != torch.bfloat16
                or teacher[w].shape != (width, width)
                or ancestor[w].shape != teacher[w].shape
            ):
                raise ValueError(f"Unaligned dense projection {w}")
            measures[label] = (
                projected_planes(teacher[w], teacher[g], heads),
                projected_planes(ancestor[w], ancestor[g], heads),
            )
            normalized *= float(teacher[w].float().square().sum())
            k = np.zeros(width, dtype=bool)
            k[config[key][i]["keep"]] = True
            keeps[label] = k.reshape(heads, 2, pieces)
        qm, qb = measures["q"]
        km, kb = measures["k"]
        delta = (delta_energy(qm, km, qb, kb) / normalized).numpy()
        direct = (qm.square().sum(dim=(-1, -2)) * km.square().sum(dim=(-1, -2)) / (2 * normalized)).numpy()
        if not np.isfinite(delta).all() or not np.isfinite(direct).all():
            raise ValueError("Non-finite weight geometry")
        for h in range(heads):
            choice = choose_head(i, h, keeps["q"][h], keeps["k"][h], delta[h], direct[h])
            if choice is not None:
                choices.append(choice)
        if (i + 1) % 8 == 0:
            print("Weight-only layer coverage", i + 1, "total eligible heads", len(choices), flush=True)
    choices.sort(
        key=lambda x: (
            -x["normalized_delta_gain"],
            x["layer"],
            x["head"],
            x["restore_plane"],
            x["drop_plane"],
        )
    )
    swaps = choices[:DOSE]
    if len(swaps) != DOSE:
        raise ValueError(f"Frozen dose is unavailable: {len(choices)} eligible heads for requested {DOSE}")
    selected = {key: [] for key in KEYS.values()}
    for key in KEYS.values():
        for i, entry in enumerate(config[key]):
            keep = set(entry["keep"])
            per_head = np.bincount(np.array(sorted(keep)) // (2 * pieces), minlength=heads)
            for row in (x for x in swaps if x["layer"] == i):
                start = row["head"] * (2 * pieces)
                a = start + row["restore_plane"]
                b = start + row["drop_plane"]
                add, remove = {a, a + pieces}, {b, b + pieces}
                if add & keep or not remove <= keep:
                    raise ValueError("Applied support has unexpected RoPE completeness")
                keep = (keep - remove) | add
            new = np.bincount(np.array(sorted(keep)) // (2 * pieces), minlength=heads)
            if not np.array_equal(new, per_head) or len(keep) != len(entry["keep"]):
                raise ValueError("A single head or layer changed its physical Q/K budget")
            selected[key].append(entry | {"keep": sorted(keep)})
    for key in KEYS.values():
        removed = [set(a["keep"]) - set(b["keep"]) for a, b in zip(config[key], selected[key], strict=True)]
        added = [set(b["keep"]) - set(a["keep"]) for a, b in zip(config[key], selected[key], strict=True)]
        if sum(map(len, removed)) != 2 * DOSE or sum(map(len, added)) != 2 * DOSE:
            raise ValueError("The global matched Q/K change size is incorrect")
    return {
        "protocol_sha256": sha(LOCK),
        "eligible_layer_head_pairs": len(choices),
        "swaps": swaps,
        "alternative_config": selected,
        "sum_normalized_delta_gain": sum(r["normalized_delta_gain"] for r in swaps),
        "removed_and_restored_rows_per_side_each": 2 * DOSE,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "select"))
    cli = parser.parse_args()
    plan, original = freeze()
    print(LOCK, sha(LOCK), flush=True)
    if cli.stage == "select":
        with (WORK / "selection.lease").open("a") as lease:
            fcntl.flock(lease, fcntl.LOCK_EX)
            if MASK.exists():
                verify(LOCK, READ(MASK)["protocol_sha256"])
            else:
                write_json(MASK, select(plan, original))
        print(MASK, sha(MASK), len(READ(MASK)["swaps"]), flush=True)
