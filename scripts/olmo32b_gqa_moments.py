"""Measure static Q/K moments for sharded OLMo 3 GQA without a model forward."""

import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import save_file
from score_sharded_olmo_qk import REPO, REVISION, load_sharded, verify_payload

from drydistill.eval_data import sha256
from drydistill.weight_moments import (
    Gaussian,
    add_attention,
    embedding_gaussian,
    ff_metric_and_residual,
    quadrature,
    swiglu_moments,
)

MOMENT_MIX = 0.5


def output_strength(layer):
    attn = layer.self_attn
    value = attn.v_proj.weight.float().reshape(-1, attn.head_dim, attn.v_proj.in_features)
    out = attn.o_proj.weight.float() * layer.post_attention_layernorm.weight.float()[:, None]
    out = out.reshape(out.shape[0], -1, attn.head_dim).transpose(0, 1)
    value_gram = (value @ value.mT).repeat_interleave(attn.num_key_value_groups, dim=0)
    energy = (value_gram * (out.mT @ out)).sum(dim=(-2, -1)).clamp_min(0)
    return energy / energy.mean().clamp_min(1e-20)


@torch.inference_mode()
def measure(source, output, freeze):
    plan = json.loads(freeze.read_text())
    if (plan["repository"], plan["revision"]) != (REPO, REVISION):
        raise ValueError("Expected the pinned original official 32B protocol")
    for file, digest in plan["source_files"].items():
        if sha256(source / file) != digest:
            raise ValueError(f"Changed official source file {file}")
    verify_payload(source, plan["weights"])
    net = load_sharded(source, plan["devices"], plan["split_at"])
    embedding = net.get_input_embeddings().weight
    residual = embedding_gaussian(embedding)
    values = {"q": [], "k": [], "q_isotropic": [], "k_isotropic": [], "q_gain": [], "k_gain": [], "vo": []}
    for i, layer in enumerate(net.model.layers):
        attn = layer.self_attn
        device = attn.q_proj.weight.device
        residual = Gaussian(residual.mean.to(device), residual.covariance.to(device))
        second = residual.covariance + torch.outer(residual.mean, residual.mean)
        second *= MOMENT_MIX / second.diagonal().mean()
        second.diagonal().add_(1 - MOMENT_MIX)
        for side in ("q", "k"):
            weight = getattr(attn, f"{side}_proj").weight.float()
            values[side].append(((weight @ second) * weight).sum(-1).clamp_min(0).cpu())
            values[f"{side}_isotropic"].append(weight.square().sum(-1).cpu())
            values[f"{side}_gain"].append(getattr(attn, f"{side}_norm").weight.float().cpu())
        values["vo"].append(output_strength(layer).cpu())
        residual = add_attention(residual, layer, post_norm=True, self_mass=0.25)
        gate, up, down = (
            projection.weight.float()
            for projection in (layer.mlp.gate_proj, layer.mlp.up_proj, layer.mlp.down_proj)
        )
        nodes, weights = quadrature(device)
        moments = swiglu_moments(gate, up, residual, nodes, weights)
        _, residual = ff_metric_and_residual(
            residual, residual, gate, up, down, moments, None, layer.post_feedforward_layernorm
        )
        if not torch.isfinite(residual.mean).all() or not torch.isfinite(residual.covariance).all():
            raise ValueError(f"Nonfinite analytic residual moments after layer {i + 1}")
        print("Measured original 32B weight moments", i + 1, flush=True)
    tensors = {key: torch.stack(value) for key, value in values.items()}
    pending = output.with_suffix(".partial")
    save_file(
        tensors,
        pending,
        metadata={
            "repo": REPO,
            "revision": REVISION,
            "original_freeze_sha256": sha256(freeze),
            "source_sha256": sha256(source / "source.json"),
            "moment_mix": str(MOMENT_MIX),
            "matmul_precision": torch.get_float32_matmul_precision(),
            "calibration_tokens": "0",
            "model_forwards": "0",
            "training_steps": "0",
        },
    )
    pending.replace(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--freeze", type=Path, default=Path("reports/query_compact/32b_freeze_layer_rope.json")
    )
    args = parser.parse_args()
    torch.set_float32_matmul_precision("high")
    measure(args.source, args.output, args.freeze)
