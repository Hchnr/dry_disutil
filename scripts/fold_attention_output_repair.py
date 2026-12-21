"""Build a same-budget pruned checkpoint with a weight-only O projection repair."""

import argparse
import json
from pathlib import Path

import torch
from query_layered_frontier import policy, write_student
from transformers import AutoConfig

from drydistill.attention_output_repair import conditional_output, fit_output_head, mean_rotary
from drydistill.query_compact import PROJECTION_CONFIGS, read_weights
from drydistill.single_export import file_hash
from drydistill.single_probe import dump


def effective_projection(matrix, gain, covariance, mean, eps, shape):
    rms = ((matrix @ covariance * matrix).sum(-1) + (matrix @ mean).square()).mean().clamp_min(0)
    return ((gain / (rms + eps).sqrt())[:, None] * matrix).reshape(*shape, -1)


def mask_projection(projection, kept):
    live = torch.zeros(projection.shape[0] * projection.shape[1], device=projection.device, dtype=torch.bool)
    live[kept] = True
    return projection * live.view(*projection.shape[:-1], 1)


@torch.inference_mode()
def export(args):
    if not 0 <= args.self_mass < 1 or not 0 < args.strength <= 1 or args.output.resolve() == args.pruned.resolve():
        raise ValueError("Use a new destination, valid attention mass and nonzero strength")
    cfg = AutoConfig.from_pretrained(args.teacher, local_files_only=True)
    if cfg.model_type != "olmo3" or cfg.num_attention_heads != cfg.num_key_value_heads or cfg.attention_bias:
        raise ValueError("Expected bias-free OLMo 3 multi-head attention")
    metadata = json.loads((args.pruned / "config.json").read_text())
    teacher = read_weights(args.teacher)
    student = read_weights(args.pruned)
    heads = cfg.num_attention_heads
    width = getattr(cfg, "head_dim", None) or cfg.hidden_size // heads
    shape = (heads, width)
    weight_count = sum(t.numel() for t in student.values())
    frequencies = policy(cfg, args.context, args.device)
    rotations, diagnostics, moment_hashes = {}, [], {}
    for layer, kind in enumerate(cfg.layer_types):
        moments_file = args.moments / f"layer_{layer + 1:02}.pt"
        moment_hashes[moments_file.name] = file_hash(moments_file)
        stats = torch.load(moments_file, map_location=args.device, weights_only=True)
        covariance, mean = (stats[name].float() for name in ("covariance", "mean"))
        dimension = cfg.hidden_size
        if covariance.shape != (dimension, dimension) or mean.shape != (dimension,):
            raise ValueError(f"Unexpected moments for layer {layer + 1}")
        covariance = (covariance + covariance.T) * 0.25
        covariance.diagonal().add_(covariance.diagonal().mean().clamp_min(1e-20))
        attn = f"model.layers.{layer}.self_attn."
        q, k = (effective_projection(teacher[attn + f"{side}_proj.weight"].to(args.device).float(),
                                     teacher[attn + f"{side}_norm.weight"].to(args.device).float(),
                                     covariance, mean, cfg.rms_norm_eps, shape) for side in ("q", "k"))
        qs, ks = (mask_projection(w, metadata[PROJECTION_CONFIGS[side]][layer]["keep"])
                  for side, w in (("q", q), ("k", k)))
        v = teacher[attn + "v_proj.weight"].to(args.device).float().reshape(*shape, -1)
        o = teacher[attn + "o_proj.weight"].to(args.device).float().reshape(-1, *shape).transpose(0, 1)
        angles, factor = frequencies[layer]
        if kind not in rotations:
            window = cfg.sliding_window if kind == "sliding_attention" else None
            span = min(args.context, window or args.context)
            rotations[kind] = mean_rotary(angles / span, args.context, window)
        phase = rotations[kind]
        scale = factor ** 2 / width ** 0.5
        full, pruned = (conditional_output(qq, kk, v, covariance, phase, scale, args.self_mass)
                        for qq, kk in ((q, k), (qs, ks)))
        correction = fit_output_head(full, pruned, v, o, covariance, mean, args.self_mass)
        magnitude = correction.flatten(1).norm(dim=-1) / o.flatten(1).norm(dim=-1).clamp_min(1e-20)
        step = (0.05 / magnitude.clamp_min(1e-20)).clamp_max(1) * args.strength
        original = student[attn + "o_proj.weight"]
        if not torch.equal(original, teacher[attn + "o_proj.weight"]):
            raise ValueError("The source student must retain the teacher's O projections")
        adjusted = (o + step[:, None, None] * correction).transpose(0, 1).reshape_as(original)
        student[attn + "o_proj.weight"] = adjusted.to(original.dtype).cpu().contiguous()
        diagnostics.append({
            "layer": layer + 1,
            "feature_relative_rms": float((full-pruned).norm() / full.norm().clamp_min(1e-20)),
            "uncapped_output_relative_rms": magnitude.tolist(),
            "bf16_update_relative_rms": float((original.float() - student[attn + "o_proj.weight"].float()).norm()
                                               / original.float().norm().clamp_min(1e-20)),
        })
        print(layer + 1, diagnostics[-1]["feature_relative_rms"], diagnostics[-1]["bf16_update_relative_rms"], flush=True)
    if sum(t.numel() for t in student.values()) != weight_count:
        raise ValueError("O projection repair must retain the exact parameter count")
    digest = write_student(student, metadata, args.pruned, args.output)
    dump(args.output / "mapping.json", {
        "source_pruned": str(args.pruned), "teacher": str(args.teacher), "parameters": weight_count,
        "model_sha256": digest, "context": args.context, "self_mass": args.self_mass, "strength": args.strength,
        "input_moment_sha256": moment_hashes, "source_mapping_sha256": file_hash(args.pruned / "mapping.json"),
        "calibration_tokens": 0, "forward_passes": 0, "backward_steps": 0, "layers": diagnostics,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pruned", type=Path, required=True)
    parser.add_argument("--moments", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--teacher", type=Path, default=Path("data/models/olmo-base"))
    parser.add_argument("--context", type=int, default=2048)
    parser.add_argument("--self-mass", type=float, default=0.25)
    parser.add_argument("--strength", type=float, default=1.0)
    parser.add_argument("--device", default="cuda:7")
    export(parser.parse_args())
