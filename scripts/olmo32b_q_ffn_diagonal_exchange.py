"""Extend the matched Q/FFN trade using a trace-matched Q RMS correction."""

import argparse
import gc
from pathlib import Path

import numpy as np
import torch
from olmo32b_q_ffn_exchange import (
    FFN_RESTORED,
    FFN_TILE,
    MAX_HEAD_Q,
    MAX_LAYER_Q,
    MIN_ACTIVE_PLANES,
    PARAMETERS,
    PROJECT,
    REPORT,
    layout,
    load_json,
    restore_tensor,
)
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from score_olmo32b_ffn_diagonal_controls import risk_vectors
from score_sharded_olmo_qk import REPO, REVISION, TensorShards, load_sharded, source_index, verify_payload

from drydistill.eval_data import sha256
from drydistill.eval_run import save

RAW_DENOM_LIMIT = 0.01
DIRECT_LIMIT = 0.00025
HALF_FFN_CAP = 7680
DIAGONAL_ROWS = 64
EXPECTED_CAPACITY = 18_981
EXPECTED_RESTORE = 6304


def find_q(moments, plans, first_mask):
    first = first_mask.numpy().reshape(64, 40, 2, 64)
    live_q, live_k = layout(plans, "q", 40), layout(plans, "k", 8)
    if bool((first & ~live_q).any()):
        raise ValueError("The earlier Q deletion set is not nested in the original Q projection")
    q, qg, qi = [moments[key].double().numpy().reshape(live_q.shape) for key in ("q", "q_gain", "q_isotropic")]
    k, kg = [moments[key].double().numpy().reshape(live_k.shape) for key in ("k", "k_gain")]
    kplane = np.repeat((k * kg**2 * live_k).sum(axis=2), 5, axis=1)
    vo = np.clip(moments["vo"].numpy(), 0.25, 4)
    direct = q * qg**2 * kplane[:, :, None, :] * vo[:, :, None, None]
    direct /= (direct * live_q).sum(axis=(1, 2, 3), keepdims=True)
    raw_denom = q / q.sum(axis=(1, 2, 3), keepdims=True)
    isotropic = qi / qi.sum(axis=(1, 2, 3), keepdims=True)
    scores = raw_denom / RAW_DENOM_LIMIT + direct / DIRECT_LIMIT
    old_slots = (~live_q.reshape(64, -1)).argmax(axis=1)
    kept = live_q & ~first
    scores[~kept | (np.arange(5120)[None, :] <= old_slots[:, None]).reshape(live_q.shape)] = np.inf
    shared_k = np.repeat(live_k.any(axis=2), 5, axis=1)
    active = (kept.any(axis=2) & shared_k).sum(axis=-1)
    layer_count, head_count = first.sum(axis=(1, 2, 3)), first.sum(axis=(2, 3))
    raw_lost, direct_lost = ((value * first).sum(axis=(1, 2, 3)) for value in (raw_denom, direct))
    ordered = []
    total_cap = HALF_FFN_CAP * 3 + DIAGONAL_ROWS
    first_count = int(first.sum())
    for ix in np.argsort(scores, axis=None, kind="stable"):
        if first_count + len(ordered) >= total_cap or not np.isfinite(scores.flat[ix]):
            break
        layer, head, axis, plane = np.unravel_index(ix, scores.shape)
        last = shared_k[layer, head, plane] and not kept[layer, head, 1 - axis, plane]
        e, d = raw_denom[layer, head, axis, plane], direct[layer, head, axis, plane]
        if (
            layer_count[layer] >= MAX_LAYER_Q or head_count[layer, head] >= MAX_HEAD_Q
            or (last and active[layer, head] <= MIN_ACTIVE_PLANES)
            or raw_lost[layer] + e > RAW_DENOM_LIMIT or direct_lost[layer] + d > DIRECT_LIMIT
        ):
            continue
        kept[layer, head, axis, plane] = False
        ordered.append(ix)
        layer_count[layer] += 1
        head_count[layer, head] += 1
        active[layer, head] -= int(last)
        raw_lost[layer] += e
        direct_lost[layer] += d
    capacity = first_count + len(ordered)
    restore = (capacity - DIAGONAL_ROWS) // (3 * FFN_TILE) * FFN_TILE
    if capacity != EXPECTED_CAPACITY or restore != EXPECTED_RESTORE:
        raise ValueError(f"Frozen weight-only capacity changed: {capacity} Q rows, {restore} FFN channels")
    take = first.copy()
    take.flat[ordered[:restore * 3 + DIAGONAL_ROWS - first_count]] = True
    if (int(take.sum()) != restore * 3 + DIAGONAL_ROWS
            or not np.array_equal((~(live_q & ~take).reshape(64, -1)).argmax(axis=1), old_slots)):
        raise ValueError("Exact exchange or the original Q energy injection position changed")
    return torch.from_numpy(take.reshape(64, 5120)), [
        {"layer": i + 1, "all_added_q_rows": int(take[i].sum()), "additional_q_rows": int((take[i] & ~first[i]).sum()),
         "raw_moment_fraction": float(raw_denom[i][take[i]].sum()), "isotropic_fraction": float(isotropic[i][take[i]].sum()),
         "direct_score_fraction": float(direct[i][take[i]].sum())}
        for i in range(64)
    ]


def further_ffn(model, previous, protected):
    eligible = previous & ~protected
    recovery = EXPECTED_RESTORE - FFN_RESTORED
    left = int(eligible.sum())
    tiles_needed = recovery // FFN_TILE
    caps = [divmod(int(n) * tiles_needed, left) for n in eligible.sum(1).tolist()]
    tiles = [n for n, _ in caps]
    for i in sorted(range(len(tiles)), key=lambda i: (-caps[i][1], i))[:tiles_needed - sum(tiles)]:
        tiles[i] += 1
    dual = risk_vectors(model)["dual"]
    restore = torch.zeros_like(previous)
    for i, count in enumerate(tiles):
        order = dual[i].masked_fill(~eligible[i], -torch.inf).argsort(descending=True, stable=True)
        restore[i, order[:count * FFN_TILE]] = True
    if int(restore.sum()) != recovery or bool((restore & ~eligible).any()):
        raise ValueError("The exchange attempted to restore a protected FFN deletion")
    return previous & ~restore


def diagonal_trace(rows):
    values = rows.float()
    exact_diag = values.square().sum(0, dtype=torch.float64)
    correction = exact_diag.sqrt().to(torch.bfloat16)
    actual_diag = correction.double().square()
    full_norm2 = (values @ values.T).double().square().sum()
    diagonal_error2 = (actual_diag - exact_diag).square().sum()
    error_norm2 = (full_norm2 - exact_diag.square().sum()).clamp_min(0) + diagonal_error2
    return correction, {
        "relative_trace_error": float((actual_diag.sum() / exact_diag.sum() - 1).abs()),
        "uncompensated_gram_error": float(full_norm2.sqrt()), "corrected_gram_error": float(error_norm2.sqrt()),
        "gram_error_fraction_after_trace_correction": float((error_norm2 / full_norm2).sqrt()),
    }


def freeze(args):
    source = load_json(args.reference)
    old_profile = load_json(args.previous / "profile.json")
    old_overlay_file = args.previous / "overlay/overlay.json"
    old = load_json(old_overlay_file)
    old_scores = REPORT / "32b_q_ffn_exchange_results.json"
    anchor_scores = REPORT / "32b_ffn_diagonal_controls_holdout.json"
    earlier = load_json(args.previous / "summary.json")
    anchor = load_json(args.anchor / "dual_old_widths/summary.json")
    base = load_json(args.base_result)["holdout"]
    old_paths = (args.previous / "q_added.safetensors", args.previous / "mask.safetensors",
                 args.anchor / "dual_old_widths_mask.safetensors")
    if (
        sha256(args.reference) != sha256(REPORT / "32b_ffn_diagonal_freeze.json")
        or not base["all_cohorts_pass"] or base["overlay_sha256"] != sha256(args.base_overlay)
        or earlier != load_json(old_scores)["result"] or earlier["parameters"] != PARAMETERS
        or not anchor["holdout"]["all_cohorts_pass"] or anchor != load_json(anchor_scores)["variants"]["dual_old_widths"]
        or sha256(old_overlay_file) != earlier["overlay_sha256"] or old["base_overlay_sha256"] != base["overlay_sha256"]
        or sha256(args.moments) != old_profile["moments_sha256"]
        or [sha256(path) for path in old_paths] != [old_profile[k] for k in ("q_mask_sha256", "mask_sha256", "old_width_mask_sha256")]
    ):
        raise ValueError("The exact earlier physical Q/FFN exchange, source, or FFN anchor changed")
    with safe_open(args.moments, framework="pt") as handle:
        meta = handle.metadata()
        if ((meta["repo"], meta["revision"]) != (REPO, REVISION)
                or meta["source_sha256"] != sha256(args.source / "source.json") or meta["calibration_tokens"] != "0"):
            raise ValueError("The Q moment archive is not the frozen weight-only evidence")
    code = (f"scripts/{Path(__file__).name}", "scripts/olmo32b_q_ffn_exchange.py", "scripts/score_olmo32b_ffn.py",
            "scripts/olmo32b_ffn_diagonal.py", "scripts/score_olmo32b_ffn_diagonal_controls.py", "src/drydistill/query_compact.py")
    design = {
        "method": "nested Q/FFN exchange with one locally trace-matched BF16 RMS diagonal per layer",
        "diagonal": "square root of the sum of squares of all newly deleted Q-row weights for each residual coordinate",
        "physical_target": "largest single feasible 16-channel FFN restoration below the fixed half-budget ceiling, after the exact cost of all 64 new diagonals",
        "half_restore_cap": HALF_FFN_CAP, "weight_only_q_capacity": EXPECTED_CAPACITY,
        "restore_ffn_channels_total": EXPECTED_RESTORE, "q_rows_deleted_total": 3 * EXPECTED_RESTORE + DIAGONAL_ROWS,
        "additional_diagonal_rows": DIAGONAL_ROWS, "net_exchanged_parameters": EXPECTED_RESTORE * 3 * 5120,
        "q_priority": "sum of each Q row's denominator moment loss and relative VO-weighted live-K logit energy, separately normalized to their layer guards",
        "limits": {"denominator_moment_fraction": RAW_DENOM_LIMIT, "direct_score_fraction": DIRECT_LIMIT,
                   "max_q_axes_per_layer": MAX_LAYER_Q, "max_q_axes_per_head": MAX_HEAD_Q,
                   "reserve_active_planes_when_available": MIN_ACTIVE_PLANES, "unchanged_K_and_16_Q_PCA_rows": True},
        "calibration_tokens": 0, "model_forward_passes": 0, "model_backward_passes": 0,
        "expected_parameters": PARAMETERS, "moments_sha256": sha256(args.moments),
        "base_overlay_sha256": sha256(args.base_overlay), "base_result_sha256": sha256(args.base_result),
        "source_sha256": sha256(args.source / "source.json"), "original_32b_freeze_sha256": source["original_development_freeze_sha256"],
        "reference_sha256": sha256(args.reference), "previous_overlay_sha256": sha256(old_overlay_file),
        "previous_q_mask_sha256": sha256(old_paths[0]), "previous_ffn_mask_sha256": sha256(old_paths[1]),
        "old_width_mask_sha256": sha256(old_paths[2]), "old_scores_sha256": sha256(old_scores), "anchor_scores_sha256": sha256(anchor_scores),
        "code_sha256": {name: sha256(PROJECT / name) for name in code},
        "decision": "one weight-budget-derived candidate; both original development upper PPL ratio bounds <=1.02 before three language holdouts and cached general quality",
    }
    return source, design, old_paths


def export(args, q_mask, previous_ffn, new_ffn, records):
    existing, output = args.previous / "overlay", args.output / "overlay"
    output.mkdir(parents=True, exist_ok=True)
    desc = load_json(existing / "overlay.json")
    audit = {"identical_k_bf16": 0, "identical_linear_q_sketches": 0, "q_diagonal_rows_added": 0,
             "additional_q_rows_removed": 0, "additional_ffn_channels_restored": 0, "restored_ffn_slices": 0}
    with TensorShards(args.source, source_index(args.source)) as source:
        for i, (q_drop, previous, new) in enumerate(zip(q_mask, previous_ffn, new_ffn, strict=True)):
            shard = f"layer-{i + 1:02d}.safetensors"
            if sha256(existing / shard) != desc["sha256"][shard]:
                raise ValueError(f"A previous comparison shard changed: {shard}")
            with safe_open(existing / shard, framework="pt") as old:
                keys = tuple(old.keys())
                tensors = {name: old.get_tensor(name) for name in keys}
                stem = f"model.layers.{i}.self_attn."
                q_key, q_gain = stem + "q_proj.weight", stem + "q_norm.weight"
                q_record = desc["projections"]["q"][i]
                keep_ids = torch.tensor(q_record["keep"])
                if q_record["rank"] != 16 or q_record["diagonal"]:
                    raise ValueError("Expected original PCA tail in the previous candidate")
                keep = ~q_drop[keep_ids]
                linear = tensors[q_key][-16:]
                correction, stats = diagonal_trace(source.weight(q_key)[q_drop])
                tensors[q_key] = torch.cat((tensors[q_key][:len(keep_ids)][keep], linear, correction[None])).contiguous()
                tensors[q_gain] = tensors[q_gain].masked_fill(q_drop, 0)
                desc["projections"]["q"][i] = {"keep": keep_ids[keep].tolist(), "rank": 17, "diagonal": True}
                restored = int(previous.sum() - new.sum())
                if restored:
                    for side, axis in (("gate", 0), ("up", 0), ("down", 1)):
                        name = f"model.layers.{i}.mlp.{side}_proj.weight"
                        tensors[name] = restore_tensor(tensors[name], source.weight(name), previous, new, axis)
                        audit["restored_ffn_slices"] += 1
                temp = output / f"{shard}.partial"
                save_file(tensors, temp, metadata={"format": "pt"})
                temp.replace(output / shard)
                with safe_open(output / shard, framework="pt") as check:
                    for name in (stem + "k_proj.weight", stem + "k_norm.weight"):
                        if not check.get_tensor(name).equal(old.get_tensor(name)):
                            raise ValueError(f"Unintended K change in {name}")
                        audit["identical_k_bf16"] += 1
                    value = check.get_tensor(q_key)
                    if not value[-17:-1].equal(linear) or not value[-1].equal(correction):
                        raise ValueError(f"The exact PCA rows or added BF16 diagonal changed in {q_key}")
                    audit["identical_linear_q_sketches"] += 1
                    audit["q_diagonal_rows_added"] += 1
                extra_q = int((~keep).sum())
                audit["additional_q_rows_removed"] += extra_q
                audit["additional_ffn_channels_restored"] += restored
                if extra_q != records[i]["additional_q_rows"]:
                    raise ValueError("Additional Q weights differ from the frozen mask")
                records[i].update(stats, width=int((~new).sum()), further_ffn_channels_restored=restored)
            desc["sha256"][shard] = sha256(output / shard)
            print("Exported physical Q/FFN diagonal", i + 1, extra_q, restored, flush=True)
    if audit["additional_q_rows_removed"] - audit["q_diagonal_rows_added"] != 3 * audit["additional_ffn_channels_restored"]:
        raise ValueError("The new Q diagonal was not paid for by the exact structural exchange")
    desc["added_ffn_parameters_removed"] -= (EXPECTED_RESTORE - FFN_RESTORED) * 3 * 5120
    desc["mask_sha256"] = sha256(args.output / "mask.safetensors")
    desc["ffn_widths"] = [row["width"] for row in records]
    desc["exchange"] = {"q_mask_sha256": sha256(args.output / "q_added.safetensors"),
                        "previous_overlay_sha256": sha256(existing / "overlay.json"), "physical_audit": audit}
    save(output / "overlay.json", desc)
    return audit


@torch.inference_mode()
def run(args):
    original, design, paths = freeze(args)
    for name, digest in original["source_files"].items():
        if sha256(args.source / name) != digest:
            raise ValueError(f"A frozen official source file changed: {name}")
    args.output.mkdir(parents=True, exist_ok=True)
    protocol = args.output / "construction.json"
    if protocol.exists() and load_json(protocol) != design:
        raise ValueError("The frozen diagonal exchange changed")
    if not protocol.exists():
        save(protocol, design)
    if args.freeze_only:
        return
    q_first = load_file(paths[0])["q_added"]
    q_mask, layers = find_q(load_file(args.moments), load_json(args.base_overlay)["projections"], q_first)
    verify_payload(args.source, original["source_weights"])
    model = load_sharded(args.source, original["devices"], original["split_at"], args.base_overlay.parent)
    prev_ffn, protected = (load_file(path)["remove"] for path in paths[1:])
    if int(prev_ffn.sum()) != 44_544 or int(protected.sum()) != 33_792 or bool((protected & ~prev_ffn).any()):
        raise ValueError("The earlier validated FFN masks are no longer nested")
    new_ffn = further_ffn(model, prev_ffn, protected)
    count = sum(p.numel() for p in model.parameters()) - model.config.hidden_size * (3 * int(new_ffn.sum()) + int(q_mask.sum()) - DIAGONAL_ROWS)
    if count != PARAMETERS:
        raise ValueError("The new candidate has a different physical budget")
    del model
    gc.collect()
    torch.cuda.empty_cache()
    save_file({"remove": new_ffn}, args.output / "mask.safetensors")
    save_file({"q_added": q_mask}, args.output / "q_added.safetensors")
    audit = export(args, q_mask, prev_ffn, new_ffn, layers)
    save(args.output / "profile.json", {
        **design, "mask_sha256": sha256(args.output / "mask.safetensors"), "q_mask_sha256": sha256(args.output / "q_added.safetensors"),
        "construction_sha256": sha256(protocol), "layers": layers, "physical_audit": audit,
        "overlay_sha256": sha256(args.output / "overlay/overlay.json"),
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "base-overlay", "base-result", "reference", "anchor", "previous", "moments", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--freeze-only", action="store_true")
    run(parser.parse_args())
