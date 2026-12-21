"""Exchange a fixed nested FFN budget for low-impact Q rows in OLMo 3 32B."""

import argparse
import gc
import json
from pathlib import Path

import numpy as np
import torch
from olmo32b_ffn_diagonal_pressure import PARAMETERS
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from score_olmo32b_ffn_diagonal_controls import risk_vectors
from score_sharded_olmo_qk import REPO, REVISION, TensorShards, load_sharded, source_index, verify_payload

from drydistill.eval_data import sha256
from drydistill.eval_run import save

PROJECT = Path(__file__).resolve().parents[1]
REPORT = PROJECT / "reports/query_compact"
FFN_RESTORED = 4608
Q_DELETED = 3 * FFN_RESTORED
MAX_LAYER_Q = 480
MAX_HEAD_Q = 16
MIN_ACTIVE_PLANES = 16
MAX_LAYER_DENOMINATOR_ENERGY = 0.005
FFN_TILE = 16


def load_json(path):
    return json.loads(path.read_text())


def layout(projections, side, heads):
    live = np.zeros((64, heads * 128), dtype=bool)
    for i, row in enumerate(projections[side]):
        if row["rank"] != 16 or row["diagonal"]:
            raise ValueError("Expected the fixed rank-16 PCA sketches")
        live[i, row["keep"]] = True
    return live.reshape(64, heads, 2, 64)


def rank_q(moments, projections):
    live_q = layout(projections, "q", 40)
    live_k = layout(projections, "k", 8)
    q, qg, qi = [moments[key].double().numpy().reshape(live_q.shape) for key in ("q", "q_gain", "q_isotropic")]
    k, kg = [moments[key].double().numpy().reshape(live_k.shape) for key in ("k", "k_gain")]
    kplane = np.repeat((k * kg**2 * live_k).sum(axis=2), 5, axis=1)
    vo = np.clip(moments["vo"].double().numpy(), 0.25, 4)
    direct = q * qg**2 * kplane[:, :, None, :] * vo[:, :, None, None]
    direct /= (direct * live_q).sum(axis=(1, 2, 3), keepdims=True)
    denominator = q / q.sum(axis=(1, 2, 3), keepdims=True)
    isotropic = qi / qi.sum(axis=(1, 2, 3), keepdims=True)
    scores = direct + denominator
    old_slots = (~live_q.reshape(64, -1)).argmax(axis=1)
    slot_guard = (np.arange(5120)[None, :] <= old_slots[:, None]).reshape(live_q.shape)
    scores[~live_q | slot_guard] = np.inf
    paired_k = np.repeat(live_k.any(axis=2), 5, axis=1)
    kept = live_q.copy()
    active = (kept.any(axis=2) & paired_k).sum(axis=-1)
    initial_active = active.copy()
    q_count, h_count = np.zeros(64, dtype=int), np.zeros((64, 40), dtype=int)
    lost_den, lost_direct = np.zeros(64), np.zeros(64)
    remaining = Q_DELETED
    for ix in np.argsort(scores, axis=None, kind="stable"):
        if not remaining or not np.isfinite(scores.flat[ix]):
            break
        layer, head, axis, plane = np.unravel_index(ix, scores.shape)
        last = paired_k[layer, head, plane] and not kept[layer, head, 1 - axis, plane]
        cost = denominator[layer, head, axis, plane]
        if (
            q_count[layer] == MAX_LAYER_Q or h_count[layer, head] == MAX_HEAD_Q
            or (last and active[layer, head] <= MIN_ACTIVE_PLANES)
            or lost_den[layer] + cost > MAX_LAYER_DENOMINATOR_ENERGY
        ):
            continue
        kept[layer, head, axis, plane] = False
        q_count[layer] += 1
        h_count[layer, head] += 1
        active[layer, head] -= int(last)
        lost_den[layer] += cost
        lost_direct[layer] += direct[layer, head, axis, plane]
        remaining -= 1
    if remaining:
        raise ValueError(f"The predeclared conservative Q-only exchange is short by {remaining} rows")
    if not np.array_equal((~kept.reshape(64, -1)).argmax(axis=1), old_slots):
        raise ValueError("The existing RMS energy injection coordinate moved")
    if np.any(active < np.minimum(initial_active, MIN_ACTIVE_PLANES)):
        raise ValueError("A newly deleted coordinate crossed its existing GQA plane reserve")
    removed = live_q & ~kept
    diagnostics = [
        {"layer": i + 1, "q_rows_removed": int(q_count[i]), "most_new_q_axes_per_head": int(h_count[i].max()),
         "lost_q_denominator_weight_moment_fraction": float(lost_den[i]),
         "lost_q_denominator_isotropic_fraction": float(isotropic[i][removed[i]].sum()),
         "lost_relative_vo_weighted_qk_score_energy": float(lost_direct[i]),
         "max_absolute_removed_q_gain": float(np.abs(qg[i][removed[i]]).max()) if q_count[i] else 0.0}
        for i in range(64)
    ]
    return torch.from_numpy(removed.reshape(64, 5120)), diagnostics


def restore_ffn(model, old, base):
    eligible = old & ~base
    counts = eligible.sum(1).tolist()
    # Thirty percent of the previous incremental FFN count, rounded in tiles by largest remainder.
    quotas = [divmod(3 * n, 10 * FFN_TILE) for n in counts]
    tiles = [amount for amount, _ in quotas]
    remainder = FFN_RESTORED // FFN_TILE - sum(tiles)
    order = sorted(range(len(quotas)), key=lambda i: (-quotas[i][1], i))
    for i in order[:remainder]:
        tiles[i] += 1
    dual = risk_vectors(model)["dual"]
    restore = torch.zeros_like(old)
    for i, count in enumerate(tiles):
        choices = dual[i].masked_fill(~eligible[i], -torch.inf).argsort(descending=True, stable=True)
        restore[i, choices[:count * FFN_TILE]] = True
    if int(restore.sum()) != FFN_RESTORED or bool((restore & ~eligible).any()):
        raise ValueError("The equal-budget exchange did not preserve the original FFN anchor")
    return old & ~restore


def freeze(args):
    source = load_json(args.reference)
    base = load_json(args.base_result)["holdout"]
    control_file = REPORT / "32b_ffn_conditional_group_results.json"
    control = load_json(args.previous / "summary.json")
    anchor_file = REPORT / "32b_ffn_diagonal_controls_holdout.json"
    anchor = load_json(args.anchor / "dual_old_widths/summary.json")
    receipt = args.previous / "overlay/overlay.json"
    old = load_json(receipt)
    start_mask = args.previous / "mask.safetensors"
    anchor_mask = args.anchor / "dual_old_widths_mask.safetensors"
    fixed_mask_sha = load_json(args.anchor / "dual_old_widths/overlay/overlay.json")["mask_sha256"]
    if (
        sha256(args.reference) != sha256(REPORT / "32b_ffn_diagonal_freeze.json")
        or not base["all_cohorts_pass"] or base["overlay_sha256"] != sha256(args.base_overlay)
        or control != load_json(control_file)["result"] or control["parameters"] != PARAMETERS
        or anchor != load_json(anchor_file)["variants"]["dual_old_widths"] or not anchor["holdout"]["all_cohorts_pass"]
        or sha256(receipt) != control["overlay_sha256"] or old["base_overlay_sha256"] != base["overlay_sha256"]
        or old["mask_sha256"] != sha256(start_mask) or sha256(anchor_mask) != fixed_mask_sha
        or old["projections"] != load_json(args.base_overlay)["projections"]
    ):
        raise ValueError("The fixed anchor or equal-budget control changed")
    with safe_open(args.moments, framework="pt", device="cpu") as moment_file:
        metadata = moment_file.metadata()
        if ((metadata["repo"], metadata["revision"]) != (REPO, REVISION)
                or metadata["source_sha256"] != sha256(args.source / "source.json")
                or metadata["original_freeze_sha256"] != source["original_development_freeze_sha256"]
                or metadata["calibration_tokens"] != "0" or metadata["model_forwards"] != "0"):
            raise ValueError("The discovery moments are not the original text-free teacher weight estimates")
    code = (f"scripts/{Path(__file__).name}", "scripts/olmo32b_ffn_diagonal_pressure.py",
            "scripts/olmo32b_ffn_diagonal.py", "scripts/score_olmo32b_ffn.py",
            "scripts/score_olmo32b_ffn_diagonal_controls.py", "src/drydistill/query_compact.py")
    design = {
        "method": "equal-count structural exchange retaining exact K and rank-16 Q RMS sketches",
        "restore_ffn_channels": FFN_RESTORED, "remove_query_rows": Q_DELETED,
        "exchanged_parameters": FFN_RESTORED * 3 * 5120,
        "q_priority": "layer-relative V/O-weighted phase-averaged Q/K squared score contribution plus Q-row denominator weight-moment fraction",
        "q_limits": {"maximum_rows_per_layer": MAX_LAYER_Q, "maximum_rows_per_head": MAX_HEAD_Q,
                     "minimum_live_shared_k_planes_if_previously_available": MIN_ACTIVE_PLANES,
                     "maximum_lost_q_denominator_moment_fraction_per_layer": MAX_LAYER_DENOMINATOR_ENERGY,
                     "retain_original_sketch_and_energy_slot": True, "retain_all_k": True},
        "ffn_restore": "restore the highest dual-risk additional channels only, apportioned by previous additional width at 30% in 16-channel tiles",
        "calibration_tokens": 0, "model_forward_passes": 0, "model_backward_passes": 0,
        "expected_parameters": PARAMETERS, "moments_sha256": sha256(args.moments),
        "base_overlay_sha256": sha256(args.base_overlay), "base_result_sha256": sha256(args.base_result),
        "source_sha256": sha256(args.source / "source.json"),
        "original_32b_freeze_sha256": source["original_development_freeze_sha256"],
        "reference_sha256": sha256(args.reference), "previous_overlay_sha256": sha256(receipt),
        "previous_mask_sha256": sha256(start_mask), "old_width_mask_sha256": sha256(anchor_mask),
        "previous_scores_sha256": sha256(control_file), "anchor_scores_sha256": sha256(anchor_file),
        "code_sha256": {name: sha256(PROJECT / name) for name in code},
        "decision": "one equal-parameter candidate, both original development 95% paired PPL ratio upper bounds <=1.02 before holdout",
    }
    return source, design, start_mask, anchor_mask


def restore_tensor(previous, dense, old_mask, new_mask, axis):
    restored = torch.where(old_mask & ~new_mask)[0]
    live = torch.where(~new_mask)[0]
    old_positions = torch.searchsorted(live, torch.where(~old_mask)[0])
    new_positions = torch.searchsorted(live, restored)
    shape = list(previous.shape)
    shape[axis] = len(live)
    out = previous.new_empty(shape)
    out.index_copy_(axis, old_positions, previous)
    out.index_copy_(axis, new_positions, dense.index_select(axis, restored))
    return out


def export(args, q_mask, old_ffn, new_ffn, design):
    existing = args.previous / "overlay"
    output = args.output / "overlay"
    output.mkdir(parents=True, exist_ok=True)
    desc = load_json(existing / "overlay.json")
    audit = {"identical_k_bf16": 0, "identical_q_rms_sketches": 0, "layers_with_q_removals": 0,
             "restored_ffn_slices": 0, "q_rows_removed": 0, "ffn_channels_restored": 0}
    with TensorShards(args.source, source_index(args.source)) as source:
        for i, (q_drop, old_mask, new_mask) in enumerate(zip(q_mask, old_ffn, new_ffn, strict=True)):
            shard = f"layer-{i + 1:02d}.safetensors"
            if sha256(existing / shard) != desc["sha256"][shard]:
                raise ValueError(f"The exact physical same-budget comparator changed at {shard}")
            with safe_open(existing / shard, framework="pt") as old:
                names = tuple(old.keys())
                tensors = {name: old.get_tensor(name) for name in names}
                stem = f"model.layers.{i}.self_attn."
                q_key, q_gain_key = stem + "q_proj.weight", stem + "q_norm.weight"
                keep_ids = torch.tensor(desc["projections"]["q"][i]["keep"])
                fixed_rank = desc["projections"]["q"][i]["rank"]
                retain = ~q_drop[keep_ids]
                if int((~retain).sum()) != int(q_drop.sum()):
                    raise ValueError(f"The new Q mask touched a previously deleted coordinate at {shard}")
                sketch = tensors[q_key][-fixed_rank:]
                tensors[q_key] = torch.cat((tensors[q_key][:len(keep_ids)][retain], sketch)).contiguous()
                tensors[q_gain_key] = tensors[q_gain_key].masked_fill(q_drop, 0)
                desc["projections"]["q"][i]["keep"] = keep_ids[retain].tolist()
                audit["q_rows_removed"] += int(q_drop.sum())
                audit["layers_with_q_removals"] += int(q_drop.any())
                ffn_restored = int(old_mask.sum() - new_mask.sum())
                audit["ffn_channels_restored"] += ffn_restored
                if ffn_restored:
                    for side, axis in (("gate", 0), ("up", 0), ("down", 1)):
                        name = f"model.layers.{i}.mlp.{side}_proj.weight"
                        tensors[name] = restore_tensor(tensors[name], source.weight(name), old_mask, new_mask, axis)
                        audit["restored_ffn_slices"] += 1
                pending = output / f"{shard}.partial"
                save_file(tensors, pending, metadata={"format": "pt"})
                pending.replace(output / shard)
                with safe_open(output / shard, framework="pt") as checked:
                    for key in (stem + "k_proj.weight", stem + "k_norm.weight"):
                        if not checked.get_tensor(key).equal(old.get_tensor(key)):
                            raise ValueError(f"A supposedly frozen K tensor changed: {key}")
                        audit["identical_k_bf16"] += 1
                    if not checked.get_tensor(q_key)[-fixed_rank:].equal(sketch):
                        raise ValueError(f"The fixed Q RMS sketch changed: {q_key}")
                    audit["identical_q_rms_sketches"] += 1
            desc["sha256"][shard] = sha256(output / shard)
            print("Exported equal-budget Q/FFN layer", i + 1, int(q_drop.sum()), ffn_restored, flush=True)
    if audit["q_rows_removed"] != Q_DELETED or audit["ffn_channels_restored"] != FFN_RESTORED:
        raise ValueError("Q parameter removal did not exactly pay for FFN widening")
    desc["mask_sha256"] = sha256(args.output / "mask.safetensors")
    desc["ffn_widths"] = (~new_ffn).sum(1).tolist()
    desc["added_ffn_parameters_removed"] -= design["exchanged_parameters"]
    desc["exchange"] = {"q_mask_sha256": sha256(args.output / "q_added.safetensors"),
                        "previous_overlay_sha256": design["previous_overlay_sha256"], "physical_audit": audit}
    save(output / "overlay.json", desc)
    return audit


@torch.inference_mode()
def run(args):
    source, design, prior_mask, anchor_mask = freeze(args)
    for name, digest in source["source_files"].items():
        if sha256(args.source / name) != digest:
            raise ValueError(f"A frozen official source file changed: {name}")
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / "construction.json"
    if path.exists() and load_json(path) != design:
        raise ValueError("The expected exchange rule or physical reference changed")
    if not path.exists():
        save(path, design)
    if args.freeze_only:
        return
    q_mask, layers = rank_q(load_file(args.moments), load_json(args.base_overlay)["projections"])
    verify_payload(args.source, source["source_weights"])
    model = load_sharded(args.source, source["devices"], source["split_at"], args.base_overlay.parent)
    old, base = (load_file(path)["remove"] for path in (prior_mask, anchor_mask))
    if int(old.sum()) != 49_152 or int(base.sum()) != 33_792 or bool((base & ~old).any()):
        raise ValueError("Expected the exact nested equal-budget FFN comparator")
    new = restore_ffn(model, old, base)
    count = sum(p.numel() for p in model.parameters()) - model.config.hidden_size * (3 * int(new.sum()) + int(q_mask.sum()))
    if count != PARAMETERS:
        raise ValueError("The physical student is not exactly parameter-matched")
    del model
    gc.collect()
    torch.cuda.empty_cache()
    save_file({"remove": new}, args.output / "mask.safetensors")
    save_file({"q_added": q_mask}, args.output / "q_added.safetensors")
    for i, row in enumerate(layers):
        row["width"] = int((~new[i]).sum())
        row["ffn_channels_restored"] = int((old[i] & ~new[i]).sum())
    audit = export(args, q_mask, old, new, design)
    save(args.output / "profile.json", {
        **design, "mask_sha256": sha256(args.output / "mask.safetensors"),
        "q_mask_sha256": sha256(args.output / "q_added.safetensors"),
        "construction_sha256": sha256(path), "layers": layers, "physical_audit": audit,
        "overlay_sha256": sha256(args.output / "overlay/overlay.json"),
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "base-overlay", "base-result", "reference", "anchor", "previous", "moments", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--freeze-only", action="store_true")
    run(parser.parse_args())
