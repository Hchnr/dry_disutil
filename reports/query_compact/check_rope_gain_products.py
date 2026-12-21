"""Measure a joint-gain direct RoPE score bound from pinned normalization gains."""

import argparse
import json
import math
from pathlib import Path

import torch
from safetensors import safe_open

COORDINATE_CUTOFF = 1e-6
PRODUCT_CUTOFFS = (1e-8, 1e-6, 1e-5, 1e-4)
SOURCES = {
    "olmo3-32b": ("allenai/Olmo-3-1125-32B", "c2b61dae89a1ad10e4ad5653d0e46b590902607b",
                  (64, 40, 8, 128), 32_233_522_176, 1.2079441541679836),
    "olmo2-7b": ("allenai/OLMo-2-1124-7B", "7df9a82518afdecae4e8c026b27adccc8c1f0032",
                 (32, 32, 32, 128), 7_298_617_344, 1.0),
}


def measure(name, source):
    repo, revision, (layers, q_heads, key_heads, width), parameters, rotary_scale = SOURCES[name]
    q_per_key = q_heads // key_heads
    with safe_open(source, framework="pt", device="cpu") as cache:
        if (cache.metadata()["repo"], cache.metadata()["revision"]) != (repo, revision):
            raise ValueError("Unexpected gain cache revision")
        q, k = (torch.stack([cache.get_tensor(f"model.layers.{i}.self_attn.{role}_norm.weight").float().abs()
                             for i in range(layers)]).reshape(layers, heads, 2, width // 2)
                for role, heads in (("q", q_heads), ("k", key_heads)))

    q_coordinate = q < COORDINATE_CUTOFF
    k_coordinate = k < COORDINATE_CUTOFF
    product = q.amax(2) * k.amax(2).repeat_interleave(q_per_key, dim=1)
    grouped = product.reshape(layers, key_heads, q_per_key, width // 2)
    max_score_multiplier = math.sqrt((q_heads * width) * (key_heads * width) / width) * rotary_scale**2
    thresholds = []
    for cutoff in PRODUCT_CUTOFFS:
        q_mask = q_coordinate | (product < cutoff).unsqueeze(2)
        k_mask = k_coordinate | (grouped.amax(2) < cutoff).unsqueeze(2)
        q_extra = int((q_mask & ~q_coordinate).sum())
        k_extra = int((k_mask & ~k_coordinate).sum())
        # The increment removes whole block contributions. Its norm is the
        # maximum selected block norm, even when many disjoint planes disappear.
        affected = (q_mask & ~q_coordinate).any(2) | (k_mask & ~k_coordinate).any(2).repeat_interleave(q_per_key, dim=1)
        observed_max_product = float(product[affected].max()) if affected.any() else 0.0
        thresholds.append({
            "plane_gain_product_cutoff": cutoff,
            "additional_query_rows": q_extra, "additional_key_rows": k_extra,
            "potential_extra_projection_parameters_at_unchanged_sketch_rank": (q_extra+k_extra)*q_heads*width,
            "potential_extra_parameter_fraction": (q_extra+k_extra)*q_heads*width/parameters,
            "maximum_gain_product_on_incrementally_removed_planes": observed_max_product,
            "worst_case_absolute_direct_logit_delta_with_frozen_rms": observed_max_product * max_score_multiplier,
        })
    return {
        "repository": repo, "revision": revision, "query_heads": q_heads, "kv_heads": key_heads,
        "coordinate_cutoff": COORDINATE_CUTOFF,
        "coordinate_cutoff_query_rows": int(q_coordinate.sum()), "coordinate_cutoff_key_rows": int(k_coordinate.sum()),
        "rotary_amplitude_scale_bound": rotary_scale, "thresholds": thresholds,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--olmo32b", type=Path, default=Path("results/query_compact_qk/olmo32b/gains.safetensors"))
    parser.add_argument("--olmo2-7b", type=Path, default=Path("results/rope_family_audit/olmo2-7b.safetensors"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data = {"olmo3-32b": measure("olmo3-32b", args.olmo32b), "olmo2-7b": measure("olmo2-7b", args.olmo2_7b)}
    args.output.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
