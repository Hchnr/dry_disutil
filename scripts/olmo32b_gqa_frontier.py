"""Build two physical Q/K extensions of the fixed OLMo 3 32B recipe."""

import argparse
import heapq
import json
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from score_sharded_olmo_qk import GAIN_CUTOFF, REPO, REVISION, SEED, TensorShards, source_index

from drydistill.eval_data import sha256
from drydistill.eval_run import save
from drydistill.query_compact import query_weights

PRODUCT_CUTOFF = 1e-6
MOMENT_FRACTION = 0.03
RMS_WEIGHT = 0.5
MIN_ACTIVE_PLANES = 8
PROJECTIONS = ("q", "k")


def product_masks(q, k, queries_per_key):
    """Use 2D planes and the worst pairing when removing a shared K plane."""
    component = q.abs().amax(2) * k.abs().amax(2).repeat_interleave(queries_per_key, dim=1)
    group = component.unflatten(1, (-1, queries_per_key))
    return q.abs().lt(GAIN_CUTOFF) | component.lt(PRODUCT_CUTOFF).unsqueeze(2), (
        k.abs().lt(GAIN_CUTOFF) | group.amax(2).lt(PRODUCT_CUTOFF).unsqueeze(2)
    )


def rank_for_projection(weight_energy, base, mode):
    fraction = (weight_energy * base).sum(dim=(1, 2, 3)) / weight_energy.sum(dim=(1, 2, 3))
    if mode == "product":
        return torch.full_like(fraction, 16, dtype=torch.long)
    return torch.where(fraction >= 0.02, 32, torch.where(fraction >= 0.002, 16, 8))


class GroupPlanes:
    """Greedy selection over independent Q planes and complete shared-K groups."""

    def __init__(self, masks, raw, gains, output):
        q_mask, k_mask = masks
        layers, k_heads, _, planes = k_mask.shape
        self.group_size = q_mask.shape[1] // k_heads
        q_cost = (~q_mask).sum(2).unflatten(1, (k_heads, self.group_size))
        k_cost = (~k_mask).sum(2)
        self.q_cost = q_cost.numpy().copy()
        self.k_cost = k_cost.numpy().copy()
        self.q_take = np.zeros(self.q_cost.shape, dtype=np.bool_)
        self.k_take = np.zeros(self.k_cost.shape, dtype=np.bool_)
        self.left = np.count_nonzero((self.q_cost > 0) & (self.k_cost[:, :, None] > 0), axis=-1)
        self.generation = np.zeros((layers, k_heads, planes), dtype=np.int32)
        self.queue = []
        q_raw, k_raw = [value / value.sum(dim=(1, 2, 3), keepdim=True) for value in raw]
        qgain, kgain = gains
        q_weighted = (q_raw * qgain.square() * ~q_mask).sum(2)
        k_weighted = (k_raw * kgain.square() * ~k_mask).sum(2)
        head_output = output.clamp(0.25, 4.0)
        score = (
            0.5
            * q_weighted
            * k_weighted.repeat_interleave(self.group_size, dim=1)
            * head_output.unsqueeze(-1)
        )
        self.score = (
            (score / score.sum(dim=(1, 2), keepdim=True).clamp_min(1e-30))
            .unflatten(1, (k_heads, self.group_size))
            .numpy()
        )
        self.q_rms = (
            (RMS_WEIGHT * ((q_raw * ~q_mask).sum(2).square()))
            .unflatten(1, (k_heads, self.group_size))
            .numpy()
        )
        self.k_rms = (RMS_WEIGHT * ((k_raw * ~k_mask).sum(2).square())).numpy()
        for layer in range(layers):
            for head in range(k_heads):
                for plane in range(planes):
                    self.push(layer, head, plane)

    def push(self, layer, group, plane):
        version = self.generation[layer, group, plane]
        q_count = self.q_cost[layer, group, :, plane]
        k_count = self.k_cost[layer, group, plane]
        direct = self.score[layer, group, :, plane]
        q_rms = self.q_rms[layer, group, :, plane]
        for row, count in enumerate(q_count):
            if count:
                score = q_rms[row] + (direct[row] if k_count else 0)
                heapq.heappush(self.queue, (score / count, layer, group, plane, row, version))
        if k_count:
            active = q_count > 0
            score = (direct[active] + q_rms[active]).sum() + self.k_rms[layer, group, plane]
            rows = q_count.sum() + k_count
            heapq.heappush(self.queue, (score / rows, layer, group, plane, self.group_size, version))

    def choose(self, rows):
        remaining = rows
        while remaining and self.queue:
            _, layer, group, plane, action, version = heapq.heappop(self.queue)
            if version != self.generation[layer, group, plane]:
                continue
            q_count = self.q_cost[layer, group, :, plane]
            k_count = self.k_cost[layer, group, plane]
            left = self.left[layer, group]
            if action == self.group_size:
                cost = q_count.sum() + k_count
                active = q_count > 0
                if cost > remaining or np.any(active & (left <= MIN_ACTIVE_PLANES)):
                    continue
                self.q_take[layer, group, :, plane] = True
                self.k_take[layer, group, plane] = True
                self.k_cost[layer, group, plane] = 0
                left[active] -= 1
                q_count[:] = 0
            else:
                cost = q_count[action]
                if cost > remaining or (k_count and left[action] <= MIN_ACTIVE_PLANES):
                    continue
                self.q_take[layer, group, action, plane] = True
                q_count[action] = 0
                if k_count:
                    left[action] -= 1
            remaining -= int(cost)
            self.generation[layer, group, plane] += 1
            self.push(layer, group, plane)
        return rows - remaining


def tensors_from_moments(path, source, config):
    if config["num_attention_heads"] % config["num_key_value_heads"]:
        raise ValueError("Expected an equal number of queries per Key")
    with safe_open(path, framework="pt", device="cpu") as cache:
        metadata = cache.metadata()
        if (metadata["repo"], metadata["revision"]) != (REPO, REVISION) or metadata[
            "source_sha256"
        ] != sha256(source / "source.json"):
            raise ValueError("Weight moments do not come from the fixed source")
        head_dim = config.get("head_dim") or config["hidden_size"] // config["num_attention_heads"]
        dims = (config["num_attention_heads"], config["num_key_value_heads"])
        data = {}
        for tail in ("", "_isotropic", "_gain"):
            data[tail] = [
                cache.get_tensor(side + tail).double().reshape(-1, heads, 2, head_dim // 2)
                for side, heads in zip(PROJECTIONS, dims, strict=True)
            ]
        return data, cache.get_tensor("vo").double()


def build_masks(mode, data, strength, cfg, source_parameters):
    raw, isotropic, gains = (data[name] for name in ("", "_isotropic", "_gain"))
    queries_per_key = cfg["num_attention_heads"] // cfg["num_key_value_heads"]
    masks = product_masks(*gains, queries_per_key)
    baseline = [value.abs() < GAIN_CUTOFF for value in gains]
    ranks = [
        rank_for_projection(weight, mask, mode) for weight, mask in zip(isotropic, baseline, strict=True)
    ]
    requested = chosen = 0
    if mode == "moment3":
        allocator = GroupPlanes(masks, raw, gains, strength)
        physical_rows = round(MOMENT_FRACTION * source_parameters / cfg["hidden_size"])
        requested = physical_rows + sum(int(r.sum()) for r in ranks) - sum(int(m.sum()) for m in masks)
        if requested <= 0:
            raise ValueError("Proposed budget is smaller than safe pruning")
        chosen = allocator.choose(requested)
        masks = [
            masks[0] | torch.from_numpy(allocator.q_take).flatten(1, 2).unsqueeze(2),
            masks[1] | torch.from_numpy(allocator.k_take).unsqueeze(2),
        ]
        if chosen + 1 < requested:
            raise ValueError(f"Only {chosen} of {requested} additional rows are reachable under head guards")
    return masks, ranks, requested, chosen


@torch.inference_mode()
def export(args):
    output, source = args.output, args.source
    output.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((source / "config.json").read_text())
    index = source_index(source)
    data, strength = tensors_from_moments(args.moments, source, cfg)
    planned = json.loads(args.freeze.read_text())
    full_count = planned["source_parameters"]
    masks, ranks, requested, chosen = build_masks(args.mode, data, strength, cfg, full_count)
    projections = {role: [] for role in PROJECTIONS}
    replacements, hashes, records = {}, {}, []
    with TensorShards(source, index) as tensors:
        for layer in range(cfg["num_hidden_layers"]):
            new = {}
            for side, role in enumerate(PROJECTIONS):
                stem = f"model.layers.{layer}.self_attn.{role}"
                gain_key, weight_key = stem + "_norm.weight", stem + "_proj.weight"
                gain, weight = tensors.weight(gain_key), tensors.weight(weight_key)
                remove = masks[side][layer].flatten().to(args.device)
                count = int(remove.sum())
                rank = min(int(ranks[side][layer]), count - 1)
                if not 0 <= rank < count < len(gain):
                    raise ValueError(f"Invalid physical plane deletion on {stem}")
                diagonal = args.mode == "moment3" and rank > 0
                transformed, gains, keep = query_weights(
                    weight.to(args.device),
                    gain.to(args.device),
                    remove,
                    rank,
                    seed=SEED + layer,
                    diagonal=diagonal,
                )
                projections[role].append({"keep": keep.tolist(), "rank": rank, "diagonal": diagonal})
                new[weight_key], new[gain_key] = transformed.cpu().contiguous(), gains.cpu().contiguous()
                affected = data[""][side][layer].flatten()
                recorded = {
                    "layer": layer + 1,
                    "projection": role,
                    "removed": count,
                    "rank": rank,
                    "saved_parameters": weight.numel() - transformed.numel(),
                    "removed_moment_share": float(
                        affected[masks[side][layer].flatten()].sum() / affected.sum()
                    ),
                }
                records.append(recorded)
            shard = f"layer-{layer + 1:02d}.safetensors"
            temporary = output / f"{shard}.partial"
            save_file(new, temporary, metadata={"format": "pt"})
            temporary.replace(output / shard)
            replacements.update({name: shard for name in new})
            hashes[shard] = sha256(output / shard)
            print("Exported fixed GQA frontier", args.mode, layer + 1, flush=True)
    saved = sum(row["saved_parameters"] for row in records)
    save(
        output / "overlay.json",
        {
            "source_sha256": sha256(source / "source.json"),
            "projections": projections,
            "records": records,
            "replacement_index": replacements,
            "sha256": hashes,
            "saved_parameters": saved,
            "mode": args.mode,
            "calibration_tokens": 0,
            "training_steps": 0,
            "model_forwards": 0,
            "new_moment_rows_requested": requested,
            "new_moment_rows_selected": chosen,
            "moments_sha256": sha256(args.moments),
            "fraction_saved": saved / full_count,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("product", "moment3"), required=True)
    parser.add_argument("--moments", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--freeze", type=Path, required=True)
    export(parser.parse_args())
