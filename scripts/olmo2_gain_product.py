"""Extend the frozen OLMo 2 conservative mask by full planes with low gain products."""

import argparse
import json
import math
import time
from pathlib import Path

import torch
from olmo2_plane_validation import olmo2_config
from query_layered_frontier import write_student
from query_plane_frontier import projection_names

from drydistill.eval_data import sha256
from drydistill.query_compact import PROJECTION_CONFIGS, query_weights, read_weights
from drydistill.single_probe import dump


def extend_mask(gains, starting_mask, cutoff):
    """Both coordinates of both sides are covered by the product of their per-plane maxima."""
    q, k = gains.abs().amax(dim=3).unbind(dim=1)
    products = q * k
    return starting_mask | (products <= cutoff)[:, None, :, None, :], products


@torch.inference_mode()
def run(args):
    start = time.monotonic()
    plan = json.loads(args.plan.read_text())
    teacher, base, output = (Path(plan[k]) for k in ("teacher", "conservative", "candidate"))
    if output.exists():
        raise ValueError("Use a new candidate directory")
    files = {"teacher_config": teacher / "config.json", "teacher_source": teacher / "source.json",
             "conservative_mapping": base / "mapping.json", "conservative_config": base / "config.json",
             "native_scorer": Path(__file__).with_name("olmo2_plane_validation.py")}
    for name, file in files.items():
        if sha256(file) != plan[f"{name}_sha256"]:
            raise ValueError(f"The frozen input changed: {file}")
    config = olmo2_config(teacher)
    source_config = json.loads(files["teacher_config"].read_text())
    if config.num_attention_heads != config.num_key_value_heads or source_config.get("rope_scaling") is not None:
        raise ValueError("Expected native unscaled RoPE and matched Q/K head counts")
    metadata = json.loads((base / "config.json").read_text())
    original, student = read_weights(teacher), read_weights(base)
    if (sum(tensor.numel() for tensor in original.values()), sum(tensor.numel() for tensor in student.values())) != (
        plan["teacher_parameters"], plan["conservative_parameters"]
    ):
        raise ValueError("The original teacher or base parameter budget changed")
    heads, size = config.num_attention_heads, config.hidden_size
    width = size // heads
    names = list(projection_names(config.num_hidden_layers))
    gains = torch.stack([torch.stack([original[prefix + "_norm.weight"].float() for prefix in layer]) for layer in names])
    conservative = torch.ones_like(gains, dtype=torch.bool)
    for side, role in enumerate(PROJECTION_CONFIGS):
        for layer, entry in enumerate(metadata[PROJECTION_CONFIGS[role]]):
            if entry["rank"] != plan["rms_rank"] or not entry["diagonal"]:
                raise ValueError("The fixed rank-16 base partition changed")
            conservative[layer, side, entry["keep"]] = False
    if not torch.equal(conservative, gains.abs() < plan["coordinate_abs_gain_cutoff"]):
        raise ValueError("The serialized baseline is not the original per-coordinate mask")
    shape = (config.num_hidden_layers, 2, heads, 2, width // 2)
    selected, products = extend_mask(gains.reshape(shape), conservative.reshape(shape), plan["plane_gain_product_cutoff"])
    increments = selected.flatten(2) & ~conservative
    side_rows = increments.sum(dim=(0, 2)).tolist()
    if side_rows != [plan["expected_extra_query_rows"], plan["expected_extra_key_rows"]]:
        raise ValueError(f"The fixed product rule produced unexpected extra rows: {side_rows}")
    energy = []
    print("MASK", side_rows, "target parameters", plan["expected_candidate_parameters"], flush=True)
    for i, prefixes in enumerate(names):
        for side, (role, prefix) in enumerate(zip(PROJECTION_CONFIGS, prefixes, strict=True)):
            extra = increments[i, side]
            if not extra.any():
                continue
            key, norm = prefix + "_proj.weight", prefix + "_norm.weight"
            full = original[key].to(args.device)
            removed = selected[i, side].flatten().to(args.device)
            weight, gain, keep = query_weights(full, original[norm].to(args.device), removed, plan["rms_rank"],
                                               plan["seed"] + i, diagonal=True)
            student[key], student[norm] = weight.cpu(), gain.cpu()
            metadata[PROJECTION_CONFIGS[role]][i] = {"keep": keep.tolist(), "rank": plan["rms_rank"], "diagonal": True}
            row_squared = full.float().square().sum(dim=1)
            scale = row_squared.sum()
            energy.append({"layer": i + 1, "projection": role, "additional_rows": int(extra.sum()),
                           "baseline_removed_energy_fraction": float(row_squared[conservative[i, side].to(args.device)].sum() / scale),
                           "extra_removed_energy_fraction": float(row_squared[extra.to(args.device)].sum() / scale)})
            del full, weight, gain
    params = sum(tensor.numel() for tensor in student.values())
    if params != plan["expected_candidate_parameters"] or plan["conservative_parameters"] - params != sum(side_rows) * size:
        raise ValueError("The physical row savings do not match the frozen budget")
    affected = increments.reshape(shape).any(dim=(1, 3))
    max_product = float(products[affected].max())
    model_hash = write_student(student, metadata, teacher, output)
    mapping = {"mode": "conservative_plus_product_rank16", "teacher": str(teacher), "base": str(base),
               "parameters": params, "original_parameters": plan["teacher_parameters"], "model_sha256": model_hash,
               "calibration_tokens": 0, "forward_passes": 0, "backward_steps": 0, "rms_rank": plan["rms_rank"],
               "extra_query_rows": side_rows[0], "extra_key_rows": side_rows[1],
               "incremental_affected_planes": int(affected.sum()), "obs_max_gain_product": max_product,
               "exact_denominator_direct_logit_bound": max_product * size / math.sqrt(width),
               "layer_energy": energy, "plan_sha256": sha256(args.plan), "exporter_sha256": sha256(__file__),
               "source_sha256": plan["teacher_source_sha256"], "base_mapping_sha256": plan["conservative_mapping_sha256"],
               "export_seconds": time.monotonic() - start}
    dump(output / "mapping.json", mapping)
    print("EXPORTED", params, model_hash, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=Path("reports/query_compact/olmo2_gain_product/plan.json"))
    parser.add_argument("--device", default="cuda:6")
    run(parser.parse_args())
