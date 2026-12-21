"""Enumerate certified axis subsets of real OLMo 3 32B shared-K groups."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import torch
from olmo2_bounded_axes import plane_bound
from safetensors.torch import save_file
from score_sharded_olmo_qk import REPO, REVISION, TensorShards, source_index
from transformers import AutoConfig
from transformers.models.olmo3.modeling_olmo3 import Olmo3RotaryEmbedding

from drydistill.eval_data import sha256
from drydistill.eval_run import save

CAP = math.log(1.02) / 2
RANK = 16
ROLES = ("q", "k")


def mask_choices():
    """Choices remove neither axis, one axis, or both axes."""
    return torch.tensor([[False, False], [True, False], [False, True], [True, True]])


def pair(q, k):
    return torch.stack((q, k.unsqueeze(-2).expand_as(q)), dim=-2)


def most_shared_axes(q_gain, k_gain, q_old, k_old, block_limit, codes=range(4)):
    """Maximize the total physical count, counting shared K axes once."""
    axes = mask_choices().to(q_old.device)
    q_best, k_best = q_old.clone(), k_old.clone()
    sizes = torch.zeros_like(k_old[..., 0], dtype=torch.long)
    max_bound = torch.zeros_like(k_gain[..., 0])
    gains = pair(q_gain, k_gain)
    original = pair(q_old, k_old)
    for k_code in codes:
        k = k_old | axes[k_code]
        local = q_old.clone()
        counts = torch.full_like(q_old[..., 0], -1, dtype=torch.long)
        bounds = torch.full_like(q_gain[..., 0], torch.inf)
        for q_code in codes:
            q = q_old | axes[q_code]
            bound = plane_bound(gains, original, pair(q, k))
            count = (q & ~q_old).sum(-1)
            preferred = (count > counts) | ((count == counts) & (bound < bounds))
            use = (bound <= block_limit) & preferred
            local = torch.where(use[..., None], q, local)
            counts = torch.where(use, count, counts)
            bounds = torch.where(use, bound, bounds)
        size = counts.sum(-1) + (k & ~k_old).sum(-1)
        valid = (counts >= 0).all(-1)
        bound = bounds.amax(-1)
        preferred = (size > sizes) | ((size == sizes) & (bound < max_bound))
        use = valid & preferred
        q_best = torch.where(use[..., None, None], local, q_best)
        k_best = torch.where(use[..., None], k, k_best)
        sizes = torch.where(use, size, sizes)
        max_bound = torch.where(use, bound, max_bound)
    bound = plane_bound(gains, original, pair(q_best, k_best))
    if (bound > block_limit).any():
        raise ValueError(f"Selected group exceeded its direct limit by {float((bound - block_limit).max())}")
    if not torch.allclose(bound.amax(-1), max_bound, rtol=1e-14, atol=0):
        raise ValueError("Selected group differs from its independently recomputed direct bound")
    if not ((q_best & ~q_old).sum((-2, -1)) + (k_best & ~k_old).sum(-1)).equal(sizes):
        raise ValueError("Shared-K coordinates must be charged exactly once")
    return q_best, k_best, bound.amax(-1)


def plane_views(q, k, layers, q_heads, kv_heads, width):
    q = q.reshape(layers, kv_heads, q_heads // kv_heads, 2, width // 2).permute(0, 1, 4, 2, 3)
    k = k.reshape(layers, kv_heads, 2, width // 2).permute(0, 1, 3, 2)
    return q, k


def axis_views(q, k):
    layers = q.shape[0]
    return q.permute(0, 1, 3, 4, 2).reshape(layers, -1), k.permute(0, 1, 3, 2).reshape(layers, -1)


@torch.inference_mode()
def measure(args):
    from drydistill.olmo_rope import olmo_sliding_rotary_config

    base = json.loads(args.base_overlay.read_text())
    base_receipt = json.loads(args.base_result.read_text())
    parent = base_receipt["holdout"]
    source_sha = sha256(args.source / "source.json")
    source = json.loads((args.source / "source.json").read_text())
    if (source["repo"], source["revision"]) != (REPO, REVISION) or base["source_sha256"] != source_sha:
        raise ValueError("Expected the pinned official OLMo 3 32B source")
    if (
        base_receipt["admitted"] != "product"
        or not parent["all_cohorts_pass"]
        or sha256(args.base_overlay) != parent["overlay_sha256"]
    ):
        raise ValueError("Expected the verified original GQA product student")
    cfg = AutoConfig.from_pretrained(args.source, local_files_only=True)
    layers, q_heads, kv_heads = cfg.num_hidden_layers, cfg.num_attention_heads, cfg.num_key_value_heads
    width = getattr(cfg, "head_dim", None) or cfg.hidden_size // q_heads
    if (layers, q_heads, kv_heads, width) != (64, 40, 8, 128):
        raise ValueError("The fixed GQA design expects 40 Q and 8 KV heads of width 128")
    local = olmo_sliding_rotary_config(cfg)
    if local is None:
        raise ValueError("Expected the original pinned source with a single shared YaRN configuration")
    amplitudes = {
        "sliding_attention": float(Olmo3RotaryEmbedding(local).attention_scaling),
        "full_attention": float(Olmo3RotaryEmbedding(cfg).attention_scaling),
    }
    multiplier = torch.tensor([amplitudes[scope] ** 2 for scope in cfg.layer_types], dtype=torch.double)
    multiplier *= math.sqrt(q_heads * kv_heads * width)
    index = source_index(args.source)
    envelope, old = [], []
    gain_hashes = {}
    with TensorShards(args.source, index) as tensors:
        for side in ROLES:
            keys = [f"model.layers.{i}.self_attn.{side}_norm.weight" for i in range(layers)]
            gains = torch.stack([tensors.weight(k) for k in keys])
            gain_hashes[side] = hashlib.sha256(gains.view(torch.uint8).numpy().tobytes()).hexdigest()
            envelope.append(gains.float().abs().maximum(gains.bfloat16().float().abs()).double())
            removed = torch.ones_like(gains, dtype=torch.bool)
            for i, entry in enumerate(base["projections"][side]):
                if entry["rank"] != RANK or entry["diagonal"]:
                    raise ValueError("Expected the verified rank-16 PCA baseline")
                removed[i, entry["keep"]] = False
            old.append(removed)
    old_q, old_k = plane_views(*old, layers, q_heads, kv_heads, width)
    q_gain, k_gain = plane_views(*envelope, layers, q_heads, kv_heads, width)
    limit = (CAP / multiplier)[:, None, None, None]
    q, k, bounds = most_shared_axes(q_gain, k_gain, old_q, old_k, limit)
    whole_q, whole_k, _ = most_shared_axes(q_gain, k_gain, old_q, old_k, limit, codes=(0, 3))
    q_axis, k_axis = axis_views(q, k)
    removed = tuple(int((a & ~b).sum()) for a, b in zip((q_axis, k_axis), old, strict=True))
    whole = int((whole_q & ~old_q).sum() + (whole_k & ~old_k).sum())
    layer_bound = bounds.flatten(1).amax(1) * multiplier
    additional = sum(removed) * cfg.hidden_size
    full = parent["parameters"] + parent["removed_parameters"]
    payload = {
        "source_sha256": source_sha,
        "official_gain_tensor_sha256": gain_hashes,
        "base_overlay_sha256": sha256(args.base_overlay),
        "base_result_sha256": sha256(args.base_result),
        "source_parameters": full,
        "base_parameters": parent["parameters"],
        "heads": {"query": q_heads, "key": kv_heads, "width": width},
        "allowed_incremental_fixed_rms_probability_ratio": 1.02,
        "native_rotary_amplitude": amplitudes,
        "fixed_rms_direct_score_cap": CAP,
        "largest_certified_increment": float(layer_bound.max()),
        "native_projection_rank": RANK,
        "added_query_rows": removed[0],
        "added_key_rows": removed[1],
        "additional_parameters": additional,
        "whole_plane_additional_row_ceiling": whole,
        "new_parameters_at_fixed_rank": parent["parameters"] - additional,
        "new_parameter_fraction_saved": (parent["removed_parameters"] + additional) / full,
        "number_of_groups_with_new_axes": int(((q & ~old_q).any((-1, -2)) | (k & ~old_k).any(-1)).sum()),
        "layers": [
            {
                "layer": i + 1,
                "rope_type": layer_type,
                "added_q": int((q_axis[i] & ~old[0][i]).sum()),
                "added_k": int((k_axis[i] & ~old[1][i]).sum()),
                "direct_bound": float(layer_bound[i]),
            }
            for i, layer_type in enumerate(cfg.layer_types)
        ],
    }
    if additional > 0:
        save_file({"q": q_axis.contiguous(), "k": k_axis.contiguous()}, args.mask)
        payload["mask_sha256"] = sha256(args.mask)
    save(args.output, payload)
    print(json.dumps({k: v for k, v in payload.items() if k != "layers"}, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--base-overlay", type=Path, required=True)
    parser.add_argument("--base-result", type=Path, required=True)
    parser.add_argument("--mask", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    measure(parser.parse_args())
