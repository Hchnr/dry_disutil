"""Allocate one fixed >4% OLMo 3 32B pressure budget using only local diagonal FFN risk."""

import argparse
import json
from pathlib import Path

import torch
from olmo2_ffn_diagonal_propagation import Marginals, embedding_marginals, ffn_marginals, swiglu_marginals
from olmo32b_ffn_diagonal import CHUNK, attention_marginals
from query_layered_ffn_frontier import budgets
from safetensors.torch import save_file
from score_sharded_olmo_qk import load_sharded, verify_payload

from drydistill.eval_data import sha256
from drydistill.eval_run import save
from drydistill.weight_moments import quadrature

AVERAGE = 768
PARAMETERS = 30_929_622_016


def choose(model):
    residual = embedding_marginals(model.model.embed_tokens.weight, CHUNK)
    ranks, costs = [], []
    for block in model.model.layers:
        mlp = block.mlp
        device = mlp.gate_proj.weight.device
        mid = attention_marginals(Marginals(residual.mean.to(device), residual.variance.to(device)), block)
        gate, up, down = (proj.weight.float() for proj in (mlp.gate_proj, mlp.up_proj, mlp.down_proj))
        moments = swiglu_marginals(gate, up, mid, *quadrature(device))
        influence, residual = ffn_marginals(mid, gate, up, down, moments, block.post_feedforward_layernorm)
        scores = (moments.second * influence).clamp_min(0)
        if not torch.isfinite(scores).all():
            raise ValueError("Nonfinite local diagonal FFN pressure score")
        order = scores.argsort(stable=True)[: 2 * AVERAGE]
        ranks.append(order.cpu())
        costs.append(torch.cat((scores.new_zeros(1), scores[order].cumsum(0))).cpu())
    removed = budgets(costs, AVERAGE)
    mask = torch.zeros((len(removed), model.config.intermediate_size), dtype=torch.bool)
    for i, (rank, count) in enumerate(zip(ranks, removed, strict=True)):
        mask[i, rank[:count]] = True
    if int(mask.sum()) != len(mask) * AVERAGE:
        raise ValueError("The predeclared 16-wide FFN pressure budget was not met")
    return mask


@torch.inference_mode()
def construct(args):
    original = json.loads(args.reference.read_text())
    base = json.loads(args.base_result.read_text())["holdout"]
    if not base["all_cohorts_pass"] or base["overlay_sha256"] != sha256(args.base_overlay):
        raise ValueError("Expected the original independent 1.703% Q/K anchor")
    for name, digest in original["source_files"].items():
        if sha256(args.source / name) != digest:
            raise ValueError(f"Changed official 32B source file {name}")
    project = Path(__file__).resolve().parents[1]
    code = (
        f"scripts/{Path(__file__).name}",
        "scripts/olmo2_ffn_diagonal_propagation.py",
        "scripts/olmo32b_ffn_diagonal.py",
        "scripts/query_layered_ffn_frontier.py",
        "src/drydistill/width_search.py",
    )
    design = {
        "method": "one forward pass over the weights, diagonal state only, local RMS risk",
        "calibration_tokens": 0,
        "model_forward_passes": 0,
        "model_backward_passes": 0,
        "layer_average_removed": AVERAGE,
        "layer_maximum_removed": 2 * AVERAGE,
        "allocation_grid": 16,
        "expected_parameters": PARAMETERS,
        "base_overlay_sha256": sha256(args.base_overlay),
        "base_result_sha256": sha256(args.base_result),
        "reference_sha256": sha256(args.reference),
        "source_sha256": sha256(args.source / "source.json"),
        "original_32b_freeze_sha256": original["original_development_freeze_sha256"],
        "code_sha256": {name: sha256(project / name) for name in code},
        "decision": "score just this one fixed physical student under the original 32B 1.02 upper bound protocol",
    }
    args.output.mkdir(parents=True, exist_ok=True)
    preregistration = args.output / "construction.json"
    if preregistration.exists() and json.loads(preregistration.read_text()) != design:
        raise ValueError("The predeclared pressure design changed")
    if not preregistration.exists():
        save(preregistration, design)
    if args.freeze_only:
        return
    verify_payload(args.source, original["source_weights"])
    model = load_sharded(args.source, original["devices"], original["split_at"], args.base_overlay.parent)
    mask = choose(model)
    count = sum(p.numel() for p in model.parameters()) - int(mask.sum()) * 3 * model.config.hidden_size
    if count != PARAMETERS:
        raise ValueError("The locked pressure budget has an unexpected physical parameter count")
    path = args.output / "mask.safetensors"
    save_file({"remove": mask}, path)
    save(args.output / "profile.json", {
        **design,
        "mask_sha256": sha256(path),
        "construction_sha256": sha256(preregistration),
        "layers": [
            {"layer": i + 1, "width": width} for i, width in enumerate((~mask).sum(1).tolist())
        ],
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "base-overlay", "base-result", "reference", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--freeze-only", action="store_true")
    construct(parser.parse_args())
