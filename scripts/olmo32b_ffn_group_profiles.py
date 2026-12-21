"""Select equal-shape 32B FFN controls from a fixed propagated weight budget."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from olmo32b_ffn_profiles import SELF_MASS, attention_gqa
from query_layered_ffn_frontier import BLOCK, budgets, layer_profile
from query_layered_frontier import norm_map, rescale_metric
from safetensors.torch import save_file
from score_sharded_olmo_qk import load_sharded, verify_payload

from drydistill.eval_data import sha256
from drydistill.eval_run import save
from drydistill.weight_moments import Gaussian, embedding_gaussian, quadrature

AVERAGE_REMOVED = 528
MAX_REMOVED = 2 * AVERAGE_REMOVED
POOL = 2 * MAX_REMOVED
MODES = ("grouped", "local_order")


def greedy_indices(interaction, count):
    """Greedy increments for 0.5 * sum(selected block) + 0.5 * sum(selected diagonal)."""
    gram = interaction.detach().cpu().double().numpy()
    marginal = gram.diagonal().copy()
    order = np.zeros(count, dtype=np.int64)
    for step in range(count):
        chosen = int(marginal.argmin())
        order[step] = chosen
        marginal += gram[:, chosen]
        marginal[chosen] = np.inf
    return torch.from_numpy(order)


def prefix_cost(interaction):
    coherent = interaction.cumsum(0).cumsum(1).diagonal().clamp_min(0)
    independent = interaction.diagonal().cumsum(0)
    return torch.cat((coherent.new_zeros(1), 0.5 * (coherent + independent))).cpu()


@torch.inference_mode()
def profiles(net):
    model = net.model
    residual = embedding_gaussian(model.embed_tokens.weight)
    traces = []
    for i, block in enumerate(model.layers):
        device = block.mlp.gate_proj.weight.device
        residual = Gaussian(residual.mean.to(device), residual.covariance.to(device))
        state, attention = attention_gqa(residual, block)
        nodes, weights = quadrature(device)
        residual, layer = layer_profile(state, block, nodes, weights, POOL)
        if not torch.isfinite(residual.mean).all() or not torch.isfinite(residual.covariance).all():
            raise ValueError(f"Nonfinite high-budget 32B FFN closure at layer {i + 1}")
        traces.append((*layer, attention.cpu()))
        print("Measured high-budget 32B FFN analytic moments", i + 1, flush=True)
    device = net.lm_head.weight.device
    head = net.lm_head.weight.float()
    mean = head.mean(0)
    covariance = head.T @ head - len(head) * torch.outer(mean, mean)
    residual = Gaussian(residual.mean.to(device), residual.covariance.to(device))
    rms = norm_map(residual.mean, residual.covariance, model.norm)
    eye = torch.eye(len(mean), device=device)
    metric = rescale_metric(rms.T @ covariance @ rms, eye)
    masks, costs = {mode: [] for mode in MODES}, {mode: [] for mode in MODES}
    for i, (tail, directions, channel_second, jf, ja) in zip(
        reversed(range(len(traces))), reversed(traces), strict=True
    ):
        directions = directions.to(device)
        interaction = ((directions.T @ metric @ directions) * channel_second.to(device)).cpu()
        interaction = (interaction + interaction.T) * 0.5
        if not torch.isfinite(interaction).all():
            raise ValueError(f"Nonfinite high-budget 32B FFN interaction energy at layer {i + 1}")
        order = greedy_indices(interaction, MAX_REMOVED)
        masks["grouped"].append(tail[order])
        costs["grouped"].append(prefix_cost(interaction[order][:, order]))
        masks["local_order"].append(tail[:MAX_REMOVED])
        costs["local_order"].append(prefix_cost(interaction[:MAX_REMOVED, :MAX_REMOVED]))
        tangent = (eye + jf.to(device)) @ (eye + ja.to(device))
        metric = rescale_metric(tangent.T @ metric @ tangent, eye)
        print("Compared fixed FFN group order and local control", i + 1, flush=True)
    return (
        {key: list(reversed(value)) for key, value in masks.items()},
        {key: list(reversed(value)) for key, value in costs.items()},
    )


@torch.inference_mode()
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
    ranks, costs = profiles(model)
    removed = budgets(costs["grouped"], AVERAGE_REMOVED)
    width = model.config.intermediate_size
    gain = sum(removed) * model.config.hidden_size * 3
    if sum(removed) != len(removed) * AVERAGE_REMOVED or max(removed) > MAX_REMOVED:
        raise ValueError("The FFN widths do not preserve the fixed mean and per-layer cap")
    args.output.mkdir(parents=True, exist_ok=True)
    for mode in MODES:
        mask = torch.zeros((len(removed), width), dtype=torch.bool)
        stats = []
        for i, (count, order) in enumerate(zip(removed, ranks[mode], strict=True)):
            mask[i, order[:count]] = True
            stats.append(
                {
                    "layer": i + 1,
                    "width": width - count,
                    "removed": count,
                    "transported_risk": float(costs[mode][i][count]),
                    "uniform_transported_risk": float(costs[mode][i][AVERAGE_REMOVED]),
                    "fixed_width_control_overlap": len(
                        set(ranks["grouped"][i][:count].tolist())
                        & set(ranks["local_order"][i][:count].tolist())
                    ),
                }
            )
        path = args.output / f"{mode}_mask.safetensors"
        pending = path.with_suffix(".partial")
        save_file({"remove": mask}, pending)
        pending.replace(path)
        report = {
            "mode": mode,
            "source_sha256": sha256(args.source / "source.json"),
            "base_overlay_sha256": sha256(args.base_overlay),
            "base_result_sha256": sha256(args.base_result),
            "original_32b_freeze_sha256": sha256(args.original_freeze),
            "mask_sha256": sha256(path),
            "mean_ffn_removed": AVERAGE_REMOVED,
            "max_ffn_removed": MAX_REMOVED,
            "local_candidate_pool": POOL,
            "ffn_width_block": BLOCK,
            "q_heads": model.config.num_attention_heads,
            "kv_heads": model.config.num_key_value_heads,
            "self_mass": SELF_MASS,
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
        save(args.output / f"{mode}_profile.json", report)
        print(
            "FIXED_MASK", mode, report["expected_parameters"], report["expected_fraction_saved"], flush=True
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--base-overlay", type=Path, required=True)
    parser.add_argument("--base-result", type=Path, required=True)
    parser.add_argument("--original-freeze", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    torch.set_float32_matmul_precision("high")
    measure(parser.parse_args())
