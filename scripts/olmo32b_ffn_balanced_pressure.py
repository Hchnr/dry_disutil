"""Extend the verified old-width 32B student by balancing marginal FFN risk across layers."""

import argparse
import json
from pathlib import Path

import torch
from olmo32b_ffn_diagonal_pressure import PARAMETERS
from safetensors.torch import load_file, save_file
from score_olmo32b_ffn_diagonal_controls import risk_vectors, select
from score_sharded_olmo_qk import load_sharded, verify_payload

from drydistill.eval_data import sha256
from drydistill.eval_run import save
from drydistill.width_search import optimal_widths

PROJECT = Path(__file__).resolve().parents[1]
REPORT = PROJECT / "reports/query_compact"
BLOCK = 16
AVERAGE_ADDED = 240
MAX_TOTAL = 1152
MAX_ADDED = 2 * AVERAGE_ADDED


def allocate(scores, anchor):
    ranks, options, losses, scales = [], [], [], []
    original_counts = anchor.sum(1).tolist()
    for risk, deleted, count in zip(scores, anchor, original_counts, strict=True):
        remaining = risk.masked_fill(deleted, torch.inf).argsort(stable=True)[:MAX_ADDED]
        raw = risk[remaining].double()
        scale = float(raw[:AVERAGE_ADDED].median())
        if scale <= 0 or not torch.isfinite(raw).all() or bool(deleted[remaining].any()):
            raise ValueError("The remaining FFN risk tail cannot be normalized safely")
        cap = min(MAX_ADDED, MAX_TOTAL - count)
        grid = list(range(0, cap + 1, BLOCK))
        cumulative = torch.cat((raw.new_zeros(1), (raw / scale).cumsum(0)))
        ranks.append(remaining)
        options.append([width // BLOCK for width in grid])
        losses.append(cumulative[grid].tolist())
        scales.append(scale)
    added = optimal_widths(options, losses, len(anchor) * AVERAGE_ADDED // BLOCK)
    mask = anchor.clone()
    for row, order, units in zip(mask, ranks, added, strict=True):
        row[order[: units * BLOCK]] = True
    if not torch.all(mask[anchor]) or int(mask.sum() - anchor.sum()) != len(anchor) * AVERAGE_ADDED:
        raise ValueError("The repaired FFN mask is not an exact nested extension")
    return mask, scales


def freeze(args):
    original = json.loads(args.reference.read_text())
    anchor = args.anchor / "dual_old_widths"
    anchor_mask = args.anchor / "dual_old_widths_mask.safetensors"
    anchor_desc = anchor / "overlay" / "overlay.json"
    anchor_summary = anchor / "summary.json"
    previous_summary = args.previous / "summary.json"
    confirmed = json.loads(anchor_summary.read_text())
    old_result = json.loads(previous_summary.read_text())
    overlay = json.loads(anchor_desc.read_text())
    old_mask = args.previous / "mask.safetensors"
    old_overlay = args.previous / "overlay" / "overlay.json"
    old_desc = json.loads(old_overlay.read_text())
    public_control = REPORT / "32b_ffn_diagonal_controls_holdout.json"
    public_pressure = REPORT / "32b_ffn_diagonal_pressure_results.json"
    if (
        sha256(args.reference) != sha256(REPORT / "32b_ffn_diagonal_freeze.json")
        or not confirmed["holdout"]["all_cohorts_pass"]
        or confirmed != json.loads(public_control.read_text())["variants"]["dual_old_widths"]
        or old_result != json.loads(public_pressure.read_text())["result"]
        or confirmed["parameters"] != 31_165_551_616
        or old_result["parameters"] != PARAMETERS
        or old_result["holdout"] is not None
        or confirmed["overlay_sha256"] != sha256(anchor_desc)
        or old_result["overlay_sha256"] != sha256(old_overlay)
        or overlay["mask_sha256"] != sha256(anchor_mask)
        or old_desc["mask_sha256"] != sha256(old_mask)
        or overlay["base_overlay_sha256"] != sha256(args.base_overlay)
        or old_desc["base_overlay_sha256"] != sha256(args.base_overlay)
    ):
        raise ValueError("Expected the independently confirmed old-width physical anchor and failed equal-budget control")
    base = json.loads(args.base_result.read_text())["holdout"]
    if not base["all_cohorts_pass"] or base["overlay_sha256"] != sha256(args.base_overlay):
        raise ValueError("The shared official Q/K anchor changed")
    code = (
        f"scripts/{Path(__file__).name}",
        "scripts/olmo2_ffn_diagonal_propagation.py",
        "scripts/olmo32b_ffn_diagonal.py",
        "scripts/olmo32b_ffn_diagonal_pressure.py",
        "scripts/score_olmo32b_ffn_diagonal_controls.py",
        "scripts/score_olmo32b_ffn.py",
        "src/drydistill/width_search.py",
    )
    design = {
        "method": "strictly extend old-width dual diagonal mask with positive per-layer tail-risk scaling",
        "risk": "max of the previously verified local and centered-vocabulary diagonal risks",
        "layer_scale": "lower median of the 240 least risky channels still present in the verified old-width student",
        "average_added_removed": AVERAGE_ADDED,
        "maximum_added_removed": MAX_ADDED,
        "maximum_total_removed": MAX_TOTAL,
        "allocation_grid": BLOCK,
        "calibration_tokens": 0,
        "model_forward_passes": 0,
        "model_backward_passes": 0,
        "expected_parameters": PARAMETERS,
        "base_overlay_sha256": sha256(args.base_overlay),
        "base_result_sha256": sha256(args.base_result),
        "reference_sha256": sha256(args.reference),
        "source_sha256": sha256(args.source / "source.json"),
        "original_32b_freeze_sha256": original["original_development_freeze_sha256"],
        "anchor_overlay_sha256": sha256(anchor_desc),
        "anchor_mask_sha256": sha256(anchor_mask),
        "anchor_widths": overlay["ffn_widths"],
        "anchor_summary_sha256": sha256(anchor_summary),
        "previous_overlay_sha256": sha256(old_overlay),
        "previous_mask_sha256": sha256(old_mask),
        "previous_summary_sha256": sha256(previous_summary),
        "code_sha256": {name: sha256(PROJECT / name) for name in code},
        "decision": "both fixed development domain PPL ratio upper bounds <=1.02 before any fixed holdout score",
    }
    return original, design, anchor_mask, old_mask


@torch.inference_mode()
def construct(args):
    original, design, anchor_path, old_path = freeze(args)
    for name, digest in original["source_files"].items():
        if sha256(args.source / name) != digest:
            raise ValueError(f"Changed official source file {name}")
    args.output.mkdir(parents=True, exist_ok=True)
    preregistration = args.output / "construction.json"
    if preregistration.exists() and json.loads(preregistration.read_text()) != design:
        raise ValueError("The predeclared balanced pressure design changed")
    if not preregistration.exists():
        save(preregistration, design)
    if args.freeze_only:
        return
    verify_payload(args.source, original["source_weights"])
    model = load_sharded(args.source, original["devices"], original["split_at"], args.base_overlay.parent)
    anchor = load_file(anchor_path)["remove"]
    old = load_file(old_path)["remove"]
    risk = risk_vectors(model)["dual"]
    if int(anchor.sum()) != 33_792 or not select(risk, design["anchor_widths"]).equal(anchor):
        raise ValueError("The frozen best old-width checkpoint did not replay bit exactly")
    mask, scales = allocate(risk, anchor)
    count = sum(p.numel() for p in model.parameters()) - int(mask.sum()) * 3 * model.config.hidden_size
    if count != PARAMETERS or int(mask.sum()) != int(old.sum()):
        raise ValueError("The equal-budget repaired 32B checkpoint has a different physical budget")
    path = args.output / "mask.safetensors"
    save_file({"remove": mask}, path)
    save(args.output / "profile.json", {
        **design,
        "mask_sha256": sha256(path),
        "construction_sha256": sha256(preregistration),
        "anchor_replayed_exactly": True,
        "anchor_removed_channels_preserved": int((mask & anchor).sum()),
        "previous_pressure_removed_channels_shared": int((mask & old).sum()),
        "layers": [
            {
                "layer": i + 1,
                "width": mask.shape[1] - int(current.sum()),
                "anchor_removed": int(base.sum()),
                "added_removed": int((current & ~base).sum()),
                "previous_pressure_removed": int(previous.sum()),
                "previous_pressure_removed_shared": int((current & previous).sum()),
                "marginal_risk_scale": scale,
            }
            for i, (current, base, previous, scale) in enumerate(zip(mask, anchor, old, scales, strict=True))
        ],
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "base-overlay", "base-result", "reference", "anchor", "previous", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--freeze-only", action="store_true")
    construct(parser.parse_args())
