"""Export fixed zero-text OLMo FFN scaling and equal-parameter allocations."""

import argparse
import json
from pathlib import Path

import torch

from drydistill.single_export import Student, clock, common_state, keep_only
from drydistill.single_probe import dump, load
from drydistill.weight_moments import (
    add_attention,
    embedding_gaussian,
    ff_metric_and_residual,
    quadrature,
    swiglu_moments,
)

UNIFORM_WIDTHS = (10816, 10624, 10560, 10112, 10048)
ALLOCATION_WIDTHS = (10624, 10048)
ALIGNMENT = 64
SELF_MASS = 0.25
PPL_THRESHOLD = 1.02


def protected_widths(layers, full, target, alignment=ALIGNMENT, edge_layers=2):
    """Retain the first and last blocks and spread the identical budget over the interior."""
    interior = layers - 2 * edge_layers
    if interior <= 0 or full % alignment or target % alignment or full <= target:
        raise ValueError("Invalid aligned budget or number of protected layers")
    drops = layers * (full - target) // alignment
    if (drops + interior - 1) // interior * alignment >= full:
        raise ValueError("Budget would remove a complete interior FFN")
    middle = [
        full - alignment * ((i + 1) * drops // interior - i * drops // interior)
        for i in range(interior)
    ]
    return [full] * edge_layers + middle + [full] * edge_layers


def relative_energy_widths(sorted_scores, target, alignment=ALIGNMENT):
    """Select the cheapest aligned groups by normalized energy, with a per-layer drop cap."""
    layers, full = sorted_scores.shape
    if full <= target or full % alignment or target % alignment:
        raise ValueError("Require an aligned reduced width")
    if not torch.isfinite(sorted_scores).all() or (sorted_scores <= 0).all(1).any():
        raise ValueError("Missing finite positive scores on at least one layer")
    if (sorted_scores[:, 1:] < sorted_scores[:, :-1]).any() or sorted_scores.min() < 0:
        raise ValueError("Channel energies must be sorted low to high")
    groups = layers * (full - target) // alignment
    cap = min(2 * (full - target), full - alignment)
    cost = sorted_scores[:, :cap].reshape(layers, -1, alignment).sum(-1)
    cost = cost.double() / sorted_scores.double().sum(-1, keepdim=True)
    # Monotonic costs within a layer make selecting the cheapest groups an exact
    # solution. Stable layer-major sorting keeps each prefix intact under ties.
    selected = cost.flatten().argsort(stable=True)[:groups] // cost.shape[1]
    return (full - alignment * torch.bincount(selected, minlength=layers)).tolist()


def prior_scores(net, device):
    residual = embedding_gaussian(net.model.embed_tokens.weight)
    nodes, weights = quadrature(device)
    scores = []
    for i, layer in enumerate(net.model.layers):
        residual = add_attention(residual, layer, post_norm=True, self_mass=SELF_MASS)
        gate, up, down = (p.weight.float() for p in (layer.mlp.gate_proj, layer.mlp.up_proj, layer.mlp.down_proj))
        moments = swiglu_moments(gate, up, residual, nodes, weights)
        metric, residual = ff_metric_and_residual(
            residual, residual, gate, up, down, moments, None, layer.post_feedforward_layernorm
        )
        if not residual.covariance.isfinite().all():
            raise FloatingPointError(f"Nonfinite OLMo residual covariance in layer {i + 1}")
        scores.append((moments.second * metric).cpu())
    return torch.stack(scores)


def plans(sorted_scores):
    layers, full = sorted_scores.shape
    for target in UNIFORM_WIDTHS:
        yield target, "uniform", [target] * layers
        if target in ALLOCATION_WIDTHS:
            yield target, "protected", protected_widths(layers, full, target)
            yield target, "relative", relative_energy_widths(sorted_scores, target)


@torch.inference_mode()
def run(args):
    torch.cuda.set_device(args.device)
    config = {
        "models": {"teacher": {"path": str(args.teacher)}},
        "sequence_length": 512,
        "quadrature_order": 24,
        "attention_self_mass": SELF_MASS,
        "attention_independent_others": 8,
        "alignment": ALIGNMENT,
        "edge_layers": 2,
        "relative_max_drop_multiplier": 2,
        "qualification": {
            "metric": "paired_student_over_teacher_perplexity_ratio",
            "upper_95_limit": PPL_THRESHOLD,
            "datasets": ["wiki_pg19_validation", "wiki_c4_validation"],
            "bootstrap_replicates": 10_000,
            "bootstrap_seed": 20261218,
        },
    }
    net, _ = load("teacher", config, args.device)
    layers = len(net.model.layers)
    full = net.config.intermediate_size
    hidden = net.config.hidden_size
    if (net.config.model_type, layers, full, hidden, net.config.hidden_act) != ("olmo3", 32, 11008, 4096, "silu"):
        raise ValueError("This scaling run expects the OLMo 3 7B architecture")
    torch.cuda.reset_peak_memory_stats(args.device)
    started = clock(args.device)
    scores = prior_scores(net, args.device)
    score_seconds = clock(args.device) - started
    score_peak = torch.cuda.max_memory_allocated(args.device)
    # Stable descending ranking exactly matches the existing uniform-width process.
    ranking = scores.argsort(dim=-1, descending=True, stable=True)
    source = json.loads((args.teacher / "source.json").read_text())
    teacher_parameters = sum(p.numel() for p in net.parameters())
    if args.anchor:
        anchor = json.loads(args.anchor.read_text())
        if source != anchor["source"] or anchor["width"] != 9216:
            raise ValueError("Unexpected previously measured reference")
        for i, order in enumerate(ranking):
            expected = anchor["layers_zero_based"][str(i)]["keep"]
            if order[:anchor["width"]].sort().values.tolist() != expected:
                raise ValueError(f"Weight-only scores do not reproduce the 9216 anchor at layer {i + 1}")
    plan_path = args.output / "plan.json"
    variants = []
    for target, method, widths in plans(scores.sort(dim=-1).values):
        if sum(widths) != target * layers:
            raise RuntimeError("Budget was not preserved")
        drops = [
            float(row[order[width:]].double().sum() / row.double().sum())
            for row, order, width in zip(scores, ranking, widths, strict=True)
        ]
        variants.append({
            "name": f"{args.teacher.name}_{target}_{method}",
            "strategy": method,
            "average_width": target,
            "layer_widths": widths,
            "parameters": teacher_parameters - 3 * hidden * layers * (full - target),
            "relative_energy_dropped": drops,
        })
    dump(plan_path, {
        "config": config, "source": source, "teacher_parameters": teacher_parameters,
        "width_9216_anchor_exact_match": bool(args.anchor), "variants": variants,
    })
    print(f"Shared score construction {score_seconds:.3f}s, peak {score_peak / 2**30:.3f} GiB", flush=True)
    common = common_state(net)
    for variant in variants:
        widths = variant["layer_widths"]
        width_config = widths[0] if len(set(widths)) == 1 else widths
        student = Student(variant["name"], width_config)
        for index, (layer, order, width) in enumerate(zip(net.model.layers, ranking, widths, strict=True)):
            begin = clock(args.device)
            weights = (layer.mlp.gate_proj.weight, layer.mlp.up_proj.weight, layer.mlp.down_proj.weight)
            keep = order[:width].sort().values
            student.add(index, keep_only(*weights, keep.to(args.device)), {"keep": keep.tolist()}, begin)
        metadata = student.save(
            args.output, common,
            {**config, "strategy": variant["strategy"], "shared_score_seconds": score_seconds,
             "score_peak_allocated_bytes": score_peak},
            args.teacher,
        )
        if metadata["parameters"] != variant["parameters"]:
            raise ValueError(f"Actual exported parameters differ from the allocation: {variant['name']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher", type=Path, default=Path("data/models/olmo-base"))
    parser.add_argument("--anchor", type=Path, default=Path("artifacts/weight_moments_olmo/olmo-base_9216_depth/mapping.json"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/weight_moments_scaling"))
    parser.add_argument("--device", default="cuda:1")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
