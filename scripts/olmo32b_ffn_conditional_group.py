"""Choose added FFN deletions conditional on the verified 32B anchor's fixed deleted channels."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from olmo2_ffn_diagonal_propagation import Marginals, embedding_marginals, swiglu_marginals
from olmo32b_ffn_diagonal import CHUNK, attention_marginals
from olmo32b_ffn_diagonal_pressure import PARAMETERS
from safetensors.torch import load_file, save_file
from score_olmo32b_ffn_diagonal_controls import risk_vectors, select
from score_sharded_olmo_qk import load_sharded, verify_payload

from drydistill.eval_data import sha256
from drydistill.eval_run import save
from drydistill.weight_moments import quadrature

PROJECT = Path(__file__).resolve().parents[1]
REPORT = PROJECT / "reports/query_compact"
POOL_MULTIPLIER = 3


def conditional_select(risk, cross, interactions, count):
    """Minimize the half-coherent group objective by stable greedy conditional increments."""
    initial = risk + cross
    marginal = initial.copy()
    chosen = np.empty(count, dtype=np.int64)
    for step in range(count):
        index = int(marginal.argmin())
        chosen[step] = index
        marginal += interactions[:, index]
        marginal[index] = np.inf
    baseline = np.arange(count)

    def costs(indices):
        return (
            float(risk[indices].sum()),
            float(cross[indices].sum()),
            float(interactions[np.ix_(indices, indices)].sum() * 0.5),
        )

    frozen, greedy = costs(baseline), costs(chosen)
    if sum(greedy) >= sum(frozen):
        return baseline, frozen, frozen
    return chosen, frozen, greedy


def layer_state(inputs, block):
    mid = attention_marginals(inputs, block)
    mlp = block.mlp
    gate, up, down = (proj.weight.float() for proj in (mlp.gate_proj, mlp.up_proj, mlp.down_proj))
    moments = swiglu_marginals(gate, up, mid, *quadrature(mid.mean.device))
    linear = moments.gate_gradient[:, None] * gate + moments.up_gradient[:, None] * up
    transform = down @ linear
    innovation = (moments.second - moments.mean.square() - moments.explained_variance).clamp_min(0)
    mean = down @ moments.mean
    variance = transform.square() @ mid.variance + down.square() @ innovation
    norm = block.post_feedforward_layernorm
    gain = Marginals(mean, variance).rms_gain(norm)
    energy = mean.square().sum() + variance.sum() + len(mean) * norm.variance_epsilon
    radial = mean / energy.clamp_min(1e-20)
    cross = transform.diagonal() * mid.variance * gain
    residual = Marginals(mid.mean + mean * gain, (mid.variance + variance * gain.square() + 2 * cross).clamp_min(0))
    return residual, (linear, mid.variance, moments.mean, down, mean, gain, radial)


def local_interactions(state, ids):
    linear, variance, activation_mean, down, mean, gain, radial = state
    affine = linear[ids] * variance.clamp_min(0).sqrt()
    selected_mean = activation_mean[ids]
    second = affine @ affine.T + torch.outer(selected_mean, selected_mean)
    selected_down = down[:, ids]
    directions = gain[:, None] * (selected_down - radial[:, None] * (mean @ selected_down))
    gram = second * (directions.T @ directions)
    gram = ((gram + gram.T) * 0.5).cpu().double().numpy()
    np.fill_diagonal(gram, 0)
    if not np.isfinite(gram).all():
        raise ValueError("Nonfinite RMS-projected channel interaction")
    return gram


def repair(model, anchor, previous):
    risks = risk_vectors(model)["dual"]
    width = model.config.intermediate_size
    if not anchor.equal(select(risks, (width - anchor.sum(1)).tolist())):
        raise ValueError("Weight-only dual scores could not replay the confirmed 3.313229% anchor")
    if not previous.equal(select(risks, (width - previous.sum(1)).tolist())):
        raise ValueError("Weight-only dual scores could not replay the fixed-width 4.045168% scalar baseline")
    residual = embedding_marginals(model.model.embed_tokens.weight, CHUNK)
    output, layers = anchor.clone(), []
    for i, (block, fixed, scalar, risk) in enumerate(zip(model.model.layers, anchor, previous, risks, strict=True)):
        device = block.mlp.gate_proj.weight.device
        inputs = Marginals(residual.mean.to(device), residual.variance.to(device))
        residual, state = layer_state(inputs, block)
        count = int(scalar.sum() - fixed.sum())
        pool = risk.masked_fill(fixed, torch.inf).argsort(stable=True)[: POOL_MULTIPLIER * count]
        fixed_ids = torch.where(fixed)[0]
        if not count or not torch.isfinite(risk[pool]).all() or not scalar[pool[:count]].all():
            raise ValueError(f"The ordered remaining pool did not preserve the fixed-width control in layer {i + 1}")
        gram = local_interactions(state, torch.cat((pool, fixed_ids)).to(device))
        size = len(pool)
        anchor_cross = gram[:size, size:].sum(1)
        added, baseline, improved = conditional_select(risk[pool].double().numpy(), anchor_cross, gram[:size, :size], count)
        output[i, pool[added]] = True
        layers.append({
            "layer": i + 1, "width": width - int(output[i].sum()), "added": count,
            "shared_added_with_scalar": int((output[i] & scalar & ~fixed).sum()),
            "scalar_independent_cost": baseline[0], "scalar_cross_anchor": baseline[1],
            "scalar_cross_added": baseline[2], "scalar_conditioned_cost": sum(baseline),
            "group_independent_cost": improved[0], "group_cross_anchor": improved[1],
            "group_cross_added": improved[2], "group_conditioned_cost": sum(improved),
        })
    if bool((anchor & ~output).any()) or not torch.equal(output.sum(1), previous.sum(1)):
        raise ValueError("The one-factor repair changed the exact layer widths or the fixed anchor")
    return output, layers


def freeze(args):
    official = json.loads(args.reference.read_text())
    base = json.loads(args.base_result.read_text())["holdout"]
    parent = args.anchor / "dual_old_widths"
    anchor_summary = json.loads((parent / "summary.json").read_text())
    scalar_summary = json.loads((args.previous / "summary.json").read_text())
    control_file = REPORT / "32b_ffn_diagonal_controls_holdout.json"
    scalar_file = REPORT / "32b_ffn_balanced_pressure_results.json"
    anchor_desc, scalar_desc = (path / "overlay/overlay.json" for path in (parent, args.previous))
    anchor_mask = args.anchor / "dual_old_widths_mask.safetensors"
    scalar_mask = args.previous / "mask.safetensors"
    descriptions = [json.loads(path.read_text()) for path in (anchor_desc, scalar_desc)]
    if (
        sha256(args.reference) != sha256(REPORT / "32b_ffn_diagonal_freeze.json")
        or not base["all_cohorts_pass"] or base["overlay_sha256"] != sha256(args.base_overlay)
        or not anchor_summary["holdout"]["all_cohorts_pass"]
        or anchor_summary != json.loads(control_file.read_text())["variants"]["dual_old_widths"]
        or scalar_summary != json.loads(scalar_file.read_text())["result"]
        or anchor_summary["parameters"] != 31_165_551_616 or scalar_summary["parameters"] != PARAMETERS
        or scalar_summary["holdout"] is not None
        or anchor_summary["overlay_sha256"] != sha256(anchor_desc)
        or scalar_summary["overlay_sha256"] != sha256(scalar_desc)
        or any(desc["base_overlay_sha256"] != base["overlay_sha256"] for desc in descriptions)
        or any(desc["mask_sha256"] != sha256(path) for desc, path in zip(descriptions, (anchor_mask, scalar_mask), strict=True))
    ):
        raise ValueError("The original Q/K anchor or physical FFN comparison records changed")
    code = (
        f"scripts/{Path(__file__).name}", "scripts/olmo32b_ffn_diagonal.py",
        "scripts/olmo32b_ffn_diagonal_pressure.py",
        "scripts/olmo2_ffn_diagonal_propagation.py", "scripts/score_olmo32b_ffn_diagonal_controls.py",
        "scripts/score_olmo32b_ffn.py", "src/drydistill/weight_moments.py",
    )
    design = {
        "method": "only reselect added FFN channels after conditioning the local RMS output energy on original deletions",
        "state": "weight-only propagated input marginal mean and variance; shared true GQA",
        "cross_activation": "SwiGLU first-order gradients times diagonal input covariance plus the product of channel means",
        "cross_output": "inner product of down directions after the local post-FFN RMS Jacobian",
        "objective": "sum dual scalar risk + sum anchor cross interactions + half ordered added-removed off-diagonal sum",
        "choice": "stable greedy from the original anchor, keep the scalar selection if the same proxy does not decrease",
        "remaining_pool_multiple": POOL_MULTIPLIER,
        "calibration_tokens": 0, "model_forward_passes": 0, "model_backward_passes": 0,
        "expected_parameters": PARAMETERS,
        "base_overlay_sha256": sha256(args.base_overlay), "base_result_sha256": sha256(args.base_result),
        "official_reference_sha256": sha256(args.reference),
        "source_sha256": sha256(args.source / "source.json"),
        "original_32b_freeze_sha256": official["original_development_freeze_sha256"],
        "fixed_widths": descriptions[1]["ffn_widths"],
        "physical_anchor_sha256": sha256(anchor_desc), "physical_scalar_control_sha256": sha256(scalar_desc),
        "anchor_mask_sha256": sha256(anchor_mask), "scalar_control_mask_sha256": sha256(scalar_mask),
        "confirmed_anchor_scores_sha256": sha256(control_file), "scalar_control_scores_sha256": sha256(scalar_file),
        "code_sha256": {name: sha256(PROJECT / name) for name in code},
        "decision": "both original development PPL ratio upper bounds <=1.02 to enter the original three holdouts",
    }
    return official, design, anchor_mask, scalar_mask


@torch.inference_mode()
def run(args):
    official, design, anchor_mask, scalar_mask = freeze(args)
    for name, digest in official["source_files"].items():
        if sha256(args.source / name) != digest:
            raise ValueError(f"Changed official weight source file {name}")
    args.output.mkdir(parents=True, exist_ok=True)
    protocol = args.output / "construction.json"
    if protocol.exists() and json.loads(protocol.read_text()) != design:
        raise ValueError("The frozen conditional pairwise design changed")
    if not protocol.exists():
        save(protocol, design)
    if args.freeze_only:
        return
    verify_payload(args.source, official["source_weights"])
    model = load_sharded(args.source, official["devices"], official["split_at"], args.base_overlay.parent)
    anchor = load_file(anchor_mask)["remove"]
    scalar = load_file(scalar_mask)["remove"]
    if int(anchor.sum()) != 33_792 or int(scalar.sum()) != 49_152 or bool((anchor & ~scalar).any()):
        raise ValueError("The archived fixed masks are not the expected nested pair")
    mask, layers = repair(model, anchor, scalar)
    count = sum(p.numel() for p in model.parameters()) - 3 * model.config.hidden_size * int(mask.sum())
    if count != PARAMETERS or [row["width"] for row in layers] != design["fixed_widths"]:
        raise ValueError("Unexpected fixed layer widths or physical parameter count")
    path = args.output / "mask.safetensors"
    save_file({"remove": mask}, path)
    save(args.output / "profile.json", {
        **design, "mask_sha256": sha256(path), "construction_sha256": sha256(protocol), "layers": layers,
        "anchor_mask_elements_preserved": int((mask & anchor).sum()),
        "scalar_control_removed_shared": int((mask & scalar).sum()),
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "base-overlay", "base-result", "reference", "anchor", "previous", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--freeze-only", action="store_true")
    run(parser.parse_args())
