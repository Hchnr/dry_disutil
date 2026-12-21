"""Allocate a fixed 32B FFN budget from Gaussian weight moments under true GQA."""

import argparse
import json
from pathlib import Path

import torch
from query_layered_ffn_frontier import BLOCK, budgets, layer_profile, risks
from query_layered_frontier import norm_map, rescale_metric
from safetensors.torch import save_file
from score_sharded_olmo_qk import load_sharded, verify_payload

from drydistill.eval_data import sha256
from drydistill.eval_run import save
from drydistill.weight_moments import Gaussian, embedding_gaussian, quadrature

AVERAGE_REMOVED = 320
SELF_MASS = 0.25


def attention_gqa(state, block):
    """Propagate the fixed GQA value/output Gaussian closure and its local Jacobian."""
    attn = block.self_attn
    value = attn.v_proj.weight.float().reshape(-1, attn.head_dim, len(state.mean))
    repeated = value.repeat_interleave(attn.num_key_value_groups, dim=0).flatten(0, 1)
    transform = attn.o_proj.weight.float() @ repeated
    mean = transform @ state.mean
    mix = SELF_MASS**2 + (1 - SELF_MASS) ** 2 / 8
    covariance = mix * (transform @ state.covariance @ transform.T)
    norm = block.post_attention_layernorm
    rms = Gaussian(mean, covariance).rms(norm)
    cross = (SELF_MASS * transform * rms[:, None]) @ state.covariance
    residual = Gaussian(
        state.mean + rms * mean, state.covariance + covariance * rms[:, None] * rms + cross + cross.T
    )
    return residual, SELF_MASS * (norm_map(mean, covariance, norm) @ transform)


@torch.inference_mode()
def profiles(net):
    model = net.model
    residual = embedding_gaussian(model.embed_tokens.weight)
    traces = []
    for i, block in enumerate(model.layers):
        device = block.mlp.gate_proj.weight.device
        residual = Gaussian(residual.mean.to(device), residual.covariance.to(device))
        nodes, weights = quadrature(device)
        state, attention = attention_gqa(residual, block)
        residual, layer = layer_profile(state, block, nodes, weights, 2 * AVERAGE_REMOVED)
        if not torch.isfinite(residual.mean).all() or not torch.isfinite(residual.covariance).all():
            raise ValueError(f"Nonfinite 32B FFN closure at layer {i + 1}")
        traces.append((*layer, attention.cpu()))
        print("Measured fixed 32B FFN weight influence", i + 1, flush=True)

    device = net.lm_head.weight.device
    head = net.lm_head.weight.float()
    mean = head.mean(0)
    covariance = head.T @ head - len(head) * torch.outer(mean, mean)
    residual = Gaussian(residual.mean.to(device), residual.covariance.to(device))
    derivative = norm_map(residual.mean, residual.covariance, model.norm)
    eye = torch.eye(len(mean), device=device)
    metric = rescale_metric(derivative.T @ covariance @ derivative, eye)
    local, transport = [], []
    for _, directions, channel_second, jf, ja in reversed(traces):
        directions, channel_second = directions.to(device), channel_second.to(device)
        local.append(risks(directions, channel_second, eye).cpu())
        transport.append(risks(directions, channel_second, metric).cpu())
        tangent = (eye + jf.to(device)) @ (eye + ja.to(device))
        metric = rescale_metric(tangent.T @ metric @ tangent, eye)
    return [row[0] for row in traces], list(reversed(local)), list(reversed(transport))


def measure(args):
    source = json.loads(args.original_freeze.read_text())
    parent = json.loads(args.base_result.read_text())["holdout"]
    if sha256(args.base_overlay) != parent["overlay_sha256"] or not parent["all_cohorts_pass"]:
        raise ValueError("Use the verified fixed 1.703% 32B Q/K anchor")
    for name, digest in source["source_files"].items():
        if sha256(args.source / name) != digest:
            raise ValueError(f"Changed official source file {name}")
    verify_payload(args.source, source["weights"])
    model = load_sharded(args.source, source["devices"], source["split_at"], args.base_overlay.parent)
    original = parent["parameters"] + parent["removed_parameters"]
    if sum(p.numel() for p in model.parameters()) != parent["parameters"]:
        raise ValueError("Q/K anchor has the wrong physical parameter count")
    ranks, local, propagated = profiles(model)
    removed = budgets(propagated, AVERAGE_REMOVED)
    width = model.config.intermediate_size
    masks = torch.zeros((len(removed), width), dtype=torch.bool)
    stats = []
    for i, (count, tail) in enumerate(zip(removed, ranks, strict=True)):
        masks[i, tail[:count]] = True
        stats.append(
            {
                "layer": i + 1,
                "width": width - count,
                "removed": count,
                "local_risk": float(local[i][count]),
                "transported_risk": float(propagated[i][count]),
                "uniform_transported_risk": float(propagated[i][AVERAGE_REMOVED]),
            }
        )
    if sum(removed) != len(removed) * AVERAGE_REMOVED or max(removed) > 2 * AVERAGE_REMOVED:
        raise ValueError("The FFN widths do not preserve the frozen average and per-layer cap")
    gain = sum(removed) * model.config.hidden_size * 3
    pending = args.mask.with_suffix(".partial")
    save_file({"remove": masks}, pending)
    pending.replace(args.mask)
    report = {
        "source_sha256": sha256(args.source / "source.json"),
        "base_overlay_sha256": sha256(args.base_overlay),
        "base_result_sha256": sha256(args.base_result),
        "original_32b_freeze_sha256": sha256(args.original_freeze),
        "mask_sha256": sha256(args.mask),
        "fixed_mean_ffn_rows_removed": AVERAGE_REMOVED,
        "fixed_max_ffn_rows_removed": 2 * AVERAGE_REMOVED,
        "ffn_width_block": BLOCK,
        "q_heads": model.config.num_attention_heads,
        "kv_heads": model.config.num_key_value_heads,
        "self_mass": SELF_MASS,
        "independent_other_tokens": 8,
        "transport_isotropic_mixture": 0.5,
        "coherent_diagonal_ffn_mixture": 0.5,
        "matmul_precision": torch.get_float32_matmul_precision(),
        "original_parameters": original,
        "base_parameters": parent["parameters"],
        "added_ffn_parameters_removed": gain,
        "expected_parameters": parent["parameters"] - gain,
        "expected_fraction_saved": (parent["removed_parameters"] + gain) / original,
        "calibration_tokens": 0,
        "model_forward_passes": 0,
        "model_backward_passes": 0,
        "layers": stats,
    }
    save(args.output, report)
    print(
        "SAVED",
        report["expected_parameters"],
        "relative compression",
        report["expected_fraction_saved"],
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--base-overlay", type=Path, required=True)
    parser.add_argument("--base-result", type=Path, required=True)
    parser.add_argument("--original-freeze", type=Path, required=True)
    parser.add_argument("--mask", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    torch.set_float32_matmul_precision("high")
    measure(parser.parse_args())
