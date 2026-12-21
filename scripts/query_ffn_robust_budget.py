"""Assign an exact FFN budget over a frozen compact-Q/K student."""

import argparse
import json
import time
from itertools import pairwise
from pathlib import Path

import torch
from compression_nll import load_checkpoint
from query_body_fisher import export as export_compact_qk
from query_body_fisher import load_masks, token_record
from query_layered_ffn_frontier import profiles
from query_layered_frontier import write_student
from query_plane_frontier import BASE_GAIN, projection_names
from safetensors.torch import load_file, save_file

from drydistill.eval_data import sha256
from drydistill.olmo_rope import olmo_layer_rope
from drydistill.query_compact import read_weights
from drydistill.single_probe import dump, load


def exact_widths(cost, grid, target, group, remainder):
    """Reserve the non-aligned cut for exactly one layer."""
    layers = len(cost)
    states = {(0, 0): (0.0, ())}
    for layer, row in enumerate(cost):
        updated = {}
        for (used, extra), (value, path) in states.items():
            for width, error in zip(grid, row.tolist(), strict=True):
                shifted = int(width % group == remainder)
                if shifted + extra > 1 or used + width > target:
                    continue
                if used + width + (layers - layer - 1) * max(grid) < target:
                    continue
                key = (used + width, shifted + extra)
                proposal = (value + error, (*path, width))
                if key not in updated or proposal < updated[key]:
                    updated[key] = proposal
        states = updated
    if (target, 1) not in states:
        raise ValueError("No exact budget with one residual-width layer")
    return list(states[target, 1][1])


def cut_curve(activation, down, norm, tail, grid, boundaries):
    """Finite output perturbation from each nested cut with the actual local RMSNorm."""
    device = activation.device
    features = activation.flatten(0, 1).float()
    directions = down.weight.float()
    full = features @ directions.T
    truth = norm(full)
    gain = truth.square().sum(-1)
    original_energy = torch.stack([gain[a:b].sum() for a, b in pairwise(boundaries)])
    tail = tail.to(device)
    tail_input = features[:, tail].contiguous()
    tail_output = directions[:, tail].contiguous()
    removed = torch.zeros_like(full)
    last = 0
    result = []
    for width in grid:
        if width:
            removed.addmm_(tail_input[:, last:width], tail_output[:, last:width].T)
        changed = norm(full - removed)
        error = (truth - changed).square().sum(-1)
        group_error = torch.stack([error[a:b].sum() for a, b in pairwise(boundaries)])
        result.append(group_error / original_energy.clamp_min(1e-30))
        last = width
    return torch.stack(result).cpu().double()


def empirical_cost(model, ranks, ids, grid, groups):
    observed = []
    handles = []
    for layer, (block, ranks_in_layer) in enumerate(zip(model.model.layers, ranks, strict=True)):
        def capture(module, args, *, tail=ranks_in_layer, norm=block.post_feedforward_layernorm, index=layer):
            if len(observed) != index:
                raise ValueError("Expected the FFNs in physical layer order")
            observed.append(cut_curve(args[0], module, norm, tail, grid, groups))
        handles.append(block.mlp.down_proj.register_forward_pre_hook(capture))
    try:
        with olmo_layer_rope(model):
            model.model(input_ids=torch.tensor([ids], device=model.device), use_cache=False)
    finally:
        for handle in handles:
            handle.remove()
    return torch.stack(observed)


def hybrid_cost(prior, observed, grid):
    reference = grid.index(64)
    empirical = observed.amax(-1)
    p = prior / prior[:, reference].sum().clamp_min(1e-30)
    e = empirical / empirical[:, reference].sum().clamp_min(1e-30)
    weights = ((e + 1e-20) / (p + 1e-20)).clamp(0.25, 4.0).sqrt()
    return p * weights, weights


def width_costs(cost, grid, dropped):
    return sum(float(c[grid.index(n)]) for c, n in zip(cost, dropped, strict=True))


def reexport_anchor(args, plan):
    """Reuse the complete frozen TailRank scoring cache at one exact smaller budget."""
    source = Path(plan["published_tail_anchor"])
    score_cache = Path(plan["anchor_score_cache"])
    anchor = Path(plan["anchor"])
    if (sha256(source / "mapping.json"), sha256(score_cache)) != (
        plan["published_tail_anchor_mapping_sha256"], plan["anchor_score_sha256"]
    ):
        raise ValueError("The original TailRank scoring cache or construction changed")
    if args.output != anchor.parent or args.output.exists():
        raise ValueError("Use the planned separate anchor directory")
    previous = json.loads((source / "mapping.json").read_text())
    state = read_weights(args.teacher)
    metadata = json.loads((args.teacher / "config.json").read_text())
    if previous["score_sha256"] != sha256(score_cache):
        raise ValueError("The scoring cache does not match the original anchor")
    scores = load_file(score_cache)
    args.reference = Path(plan["cross6_reference"])
    args.net_rows, args.seed = plan["anchor_net_qk_rows"], previous["seed"]
    cfg = json.loads((args.reference / "config.json").read_text())
    gains = torch.stack([torch.stack([state[path + "_norm.weight"] for path in names])
                         for names in projection_names(metadata["num_hidden_layers"])])
    base = gains.abs().reshape(metadata["num_hidden_layers"], 2, metadata["num_attention_heads"], 2, -1) < BASE_GAIN
    anchor_calibration = {
        **previous["calibration"], "seed_score_reuse": True, "new_forward_passes": 0,
        "split_plan_sha256": sha256(args.plan),
    }
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "plane_scores.safetensors").symlink_to(score_cache.resolve())
    export_compact_qk(
        args, "tailrankfisher512", scores["tailrankfisher512"], metadata, state, base, load_masks(cfg, base),
        anchor_calibration,
    )


def export(args, plan, tails, widths, record):
    config = json.loads((args.anchor / "config.json").read_text())
    original = read_weights(args.anchor)
    live = original.copy()
    counts = []
    for layer, (tail, width) in enumerate(zip(tails, widths, strict=True)):
        keep = torch.ones(config["intermediate_size"], dtype=torch.bool)
        keep[tail[:width]] = False
        for name in ("gate", "up", "down"):
            key = f"model.layers.{layer}.mlp.{name}_proj.weight"
            weight = live[key]
            if name == "down":
                live[key] = weight[:, keep].contiguous()
            else:
                live[key] = weight[keep].contiguous()
        counts.append(int(keep.sum()))
    config["intermediate_sizes"] = counts
    n = sum(w.numel() for w in live.values())
    if n != plan["target_parameters"] or any(live[k] is not original[k] for k in live if ".mlp." not in k):
        raise ValueError("Modified non-FFN weights or changed the exact budget")
    checkpoint = args.output / "ffnrobust512"
    digest = write_student(live, config, args.anchor, checkpoint)
    anchor = json.loads((args.anchor / "mapping.json").read_text())
    dump(checkpoint / "mapping.json", {
        "variant": "ffnrobust512", "parameters": n, "original_parameters": anchor["original_parameters"],
        "model_sha256": digest, "source": str(args.anchor), "anchor_model_sha256": anchor["model_sha256"],
        "anchor_mapping_sha256": sha256(args.anchor / "mapping.json"),
        "net_qk_rows": anchor["net_qk_rows"], "rms_rank": anchor["rms_rank"],
        "ffn_widths": counts, "ffn_removed_channels": sum(widths),
        "calibration_tokens": 512, "forward_passes": anchor["forward_passes"] + 1, "backward_steps": 0,
        "optimizer_steps": 0, "calibration": record, "scores_sha256": sha256(args.output / "curves.safetensors"),
    })
    print("EXPORTED", n, counts, flush=True)


@torch.inference_mode()
def run(args):
    plan = json.loads(args.plan.read_text())
    if args.export_anchor:
        reexport_anchor(args, plan)
        return
    args.anchor = Path(plan["anchor"])
    mapping = json.loads((args.anchor / "mapping.json").read_text())
    fixed = "anchor_mapping_sha256" in plan
    if fixed:
        valid_anchor = (sha256(args.anchor / "mapping.json"), mapping["model_sha256"]) == (
            plan["anchor_mapping_sha256"], plan["anchor_model_sha256"]
        )
    else:
        valid_anchor = (mapping["score_sha256"], mapping["net_qk_rows"], mapping["calibration"]["split_plan_sha256"]) == (
            plan["anchor_score_sha256"], plan["anchor_net_qk_rows"], sha256(args.plan),
        )
    if not valid_anchor or mapping["parameters"] != plan["anchor_parameters"]:
        raise ValueError("The fixed Q/K anchor changed")
    teacher, tokenizer = load("teacher", {"models": {"teacher": {"path": str(args.teacher)}}}, args.device)
    ids, record = token_record(tokenizer, args.calibration, 512)
    if record["doc_id"] != plan["training_doc"] or record["token_ids_sha256"]["512"] != plan["token_ids_sha256"]:
        raise ValueError("The exact calibration passage changed")
    if teacher.config.hidden_size * 3 * plan["channels_to_remove"] != mapping["parameters"] - plan["target_parameters"]:
        raise ValueError("The planned FFN exchange is not exactly parameter matched")
    regular = list(range(0, plan["regular_maximum"] + 1, plan["regular_group"]))
    grid = sorted(regular + [n + plan["single_layer_remainder"] for n in regular])
    start = time.monotonic()
    tails, curves = profiles(teacher, max(grid), plan["context"])
    prior = torch.stack(curves["transport"]).double()[:, grid]
    record["weight_prior_seconds"] = time.monotonic() - start
    del teacher
    torch.cuda.empty_cache()
    anchor = load_checkpoint(args.anchor, args.device).requires_grad_(False)
    if anchor.config.intermediate_size != 11008 or getattr(anchor.config, "intermediate_sizes", None) is not None:
        raise ValueError("The Q/K anchor must retain full FFN widths")
    start = time.monotonic()
    observed = empirical_cost(anchor, tails, ids, grid, plan["calibration_group_boundaries"])
    record["anchor_calibration_seconds"] = time.monotonic() - start
    del anchor
    torch.cuda.empty_cache()
    cost, ratio = hybrid_cost(prior, observed, grid)
    widths = exact_widths(cost, grid, plan["channels_to_remove"], plan["regular_group"], plan["single_layer_remainder"])
    prior_widths = exact_widths(prior, grid, plan["channels_to_remove"], plan["regular_group"], plan["single_layer_remainder"])
    record.update({
        "plan_sha256": sha256(args.plan), "script_sha256": sha256(__file__), "anchor_additional_forwards": 1,
        "prior_teacher_forwards": mapping["forward_passes"], "group_boundaries": plan["calibration_group_boundaries"],
        "candidate_removed_channels_per_layer": widths, "weight_only_proxy_removed_channels_per_layer": prior_widths,
        "candidate_transport_risk": width_costs(prior, grid, widths),
        "weight_only_proxy_transport_risk": width_costs(prior, grid, prior_widths),
        "candidate_calibration_risk": width_costs(observed.amax(-1), grid, widths),
        "weight_only_proxy_calibration_risk": width_costs(observed.amax(-1), grid, prior_widths),
    })
    args.output.mkdir(parents=True, exist_ok=False)
    dump(args.output / "calibration.json", record)
    save_file({
        "width_grid": torch.tensor(grid), "ordered_weak_channels": torch.stack(tails),
        "transport_prior": prior.contiguous(), "observed_group_cost": observed.contiguous(),
        "hybrid": cost.contiguous(), "bounded_adjustment": ratio.contiguous(),
    }, args.output / "curves.safetensors")
    print("CALIBRATED", record, flush=True)
    export(args, plan, tails, widths, record)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher", type=Path, default=Path("data/models/olmo-base"))
    parser.add_argument("--calibration", type=Path, default=Path("data/eval"))
    parser.add_argument("--plan", type=Path, default=Path("reports/query_compact/ffn_robust_budget/plan.json"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:6")
    parser.add_argument("--export-anchor", action="store_true")
    run(parser.parse_args())
