"""Use fixed-budget same-head plane swaps to reduce the worst calibrated query-group Fisher cost."""

import argparse
import json
import time
from itertools import pairwise
from pathlib import Path

import torch
from query_body_fisher import load_masks, token_record
from query_calibration_diversity import collect, digest
from query_history_correlated import body_gram, normalized_gram
from query_history_cross_transfer import export_with_frozen_ffn
from query_plane_frontier import BASE_GAIN, projection_names
from safetensors.torch import load_file, save_file

from drydistill.eval_data import sha256
from drydistill.query_compact import read_weights
from drydistill.single_probe import dump, load

ALIAS = "historycorrffn2048"


def grouped_score(boundaries):
    def score(query, key, rq, rk, scale, window, first_query):
        if first_query != boundaries[0] or query.shape[1] != boundaries[-1]:
            raise ValueError("The frozen query groups do not match the teacher forward")
        # After the last query in the group, all keys are causally masked.
        return torch.stack([body_gram(query[:, :end], key[:, :end], rq[:, :end], rk[:, :end], scale, window,
                                      first_query=start) for start, end in pairwise(boundaries)])
    return score


def grouped_objective(raw, prior, weight):
    """Put each group on the common diagonal scale, keeping the exact mean objective."""
    mean = raw.mean(dim=-3)
    scales = (prior / mean.diagonal(dim1=-2, dim2=-1).clamp_min(1e-30)).sqrt()
    scaled = raw * scales[..., None, :, None] * scales[..., None, None, :] * weight
    mean_scaled_diagonal = scaled.mean(dim=-3).diagonal(dim1=-2, dim2=-1)
    return scaled + torch.diag_embed(prior - mean_scaled_diagonal).unsqueeze(-3)


def swap_cost(matrix, dropped):
    """Return costs for each restore/delete pair using the full Fisher interaction terms."""
    remove = dropped.nonzero().flatten()
    keep = (~dropped).nonzero().flatten()
    product = matrix[:, remove].sum(1)
    before = product[:, remove].sum(-1)
    diagonal = matrix.diagonal(dim1=-2, dim2=-1)
    left = diagonal[:, remove] - 2 * product[:, remove]
    right = diagonal[:, keep] + 2 * product[:, keep]
    after = before[:, None, None] + left[:, :, None] + right[:, None, :] - 2 * matrix[:, remove[:, None], keep]
    return before, after, remove, keep


def choose_swaps(matrices, prior, costs, eligible, anchor, plan):
    proposals = []
    for layer, head in anchor.any(-1).nonzero().tolist():
        mat, dropped = matrices[layer, head], anchor[layer, head]
        before, after, remove, keep = swap_cost(mat, dropped)
        if keep.numel() == 0 or before.max() <= 0:
            continue
        head_prior = prior[layer, head].clamp_min(1e-30)
        log_ratio = (head_prior[remove, None].log() - head_prior[keep].log()).abs()
        row_cost = costs[layer, head]
        improvement = before.max() - after.amax(0)
        valid = (
            eligible[layer, head, keep][None, :] & (row_cost[remove, None] == row_cost[keep])
            & (log_ratio <= torch.tensor(plan["max_priority_ratio"], dtype=prior.dtype).log())
            & (improvement >= before.max() * plan["min_relative_worst_group_drop"])
            & (after.mean(0) <= before.mean() * (1 + plan["max_relative_mean_group_increase"]))
        )
        if valid.any():
            left, right = divmod(int(improvement.masked_fill(~valid, -torch.inf).argmax()), len(keep))
            proposals.append((-float(improvement[left, right]), layer, head, int(remove[left]), int(keep[right]),
                              before.tolist(), after[:, left, right].tolist()))
    chosen = anchor.clone()
    applied = sorted(proposals)[:plan["max_swaps"]]
    for _, layer, head, restore, delete, *_ in applied:
        chosen[layer, head, restore], chosen[layer, head, delete] = False, True
    return chosen, applied, len(proposals)


def freeze_inputs(plan):
    anchor, teacher = Path(plan["anchor"]), Path(plan["teacher"])
    pairs = {"teacher_config": teacher / "config.json", "anchor_mapping": anchor / "mapping.json",
             "anchor_config": anchor / "config.json", "anchor_score": anchor.parent / "plane_scores.safetensors",
             **{name: Path(plan[name]) for name in ("short_scores", "long_scores", "base_scores")}}
    for label, file in pairs.items():
        if sha256(file) != plan[f"{label}_sha256"]:
            raise ValueError(f"Changed frozen input {label}: {file}")
    return pairs


@torch.inference_mode()
def run(args):
    plan = json.loads(args.plan.read_text())
    paths = freeze_inputs(plan)
    args.output = Path(plan["outputs"]["artifact"])
    if args.output.exists():
        raise ValueError("Use a fresh export path")
    args.frozen_ffn, args.teacher = Path(plan["anchor"]), Path(plan["teacher"])
    template = json.loads(paths["anchor_mapping"].read_text())
    if (template["parameters"], template["net_qk_rows"], template["rms_rank"]) != (
        plan["target_parameters"], plan["net_qk_rows"], plan["rms_rank"]
    ):
        raise ValueError("The frozen reference has a different physical budget")
    old_base = load_file(paths["base_scores"])["base"]
    prior = load_file(paths["short_scores"])["tailrankfisher512"].double()
    gram = load_file(paths["long_scores"])["covariance"]
    old = load_file(paths["anchor_score"])[ALIAS].eq(0)
    teacher, tokenizer = load("source", {"models": {"source": {"path": str(args.teacher)}}}, args.device)
    count, boundaries = plan["unique_tokens"], plan["group_boundaries"]
    ids, provenance = token_record(tokenizer, args.calibration, count)
    if (provenance["doc_id"], provenance["dataset_sha256"], digest(ids[:512]), digest(ids[boundaries[0]:])) != (
        plan["training_doc"], plan["training_dataset_sha256"], plan["prefix512_sha256"], plan["tail128_sha256"]
    ):
        raise ValueError("The frozen training input or query IDs changed")
    torch.set_float32_matmul_precision("highest")
    now = time.monotonic()
    raw, _ = collect(teacher, torch.tensor([ids], device=args.device), old_base, tail_queries=count-boundaries[0],
                     position_ids=torch.arange(count, device=args.device)[None], fisher_score=grouped_score(boundaries))
    elapsed = time.monotonic() - now
    raw = raw[0].transpose(1, 2).contiguous()
    agreement = float((raw.mean(dim=-3) - gram).norm() / gram.norm())
    if agreement > plan["max_group_score_reconstruction_relative_error"]:
        raise ValueError(f"Grouped Fisher failed to reconstruct its frozen mean: {agreement}")
    del teacher
    torch.cuda.empty_cache()
    original = read_weights(args.teacher)
    cfg = json.loads(paths["anchor_config"].read_text())
    gain = torch.stack([torch.stack([original[name + "_norm.weight"] for name in group])
                        for group in projection_names(cfg["num_hidden_layers"])])
    base = gain.abs().reshape_as(old_base) < BASE_GAIN
    changed = (base != old_base).any(dim=(1, 3))
    affected = changed[..., :, None] | changed[..., None, :]
    raw = raw.masked_fill(affected.unsqueeze(-3), 0)
    fixed = base | old[:, None, :, None, :]
    if not torch.equal(load_masks(cfg, base), fixed):
        raise ValueError("The saved mask differs from the physical template")
    matrices = grouped_objective(raw, prior, plan["fisher_weight"])
    published = normalized_gram(gram.masked_fill(affected, 0), prior, plan["fisher_weight"])
    mean_error = float((matrices.mean(dim=-3) - published).norm() / published.norm())
    if mean_error > plan["max_group_score_reconstruction_relative_error"]:
        raise ValueError(f"The mean surrogate differs from the original policy: {mean_error}")
    costs = (~base).sum(dim=(1, 3))
    eligible = (~base).any(dim=3).all(dim=1)
    chosen, swaps, heads = choose_swaps(matrices, prior, costs, eligible, old, plan)
    if not torch.equal((chosen * costs).sum(-1), (old * costs).sum(-1)) or not swaps:
        raise ValueError("No nonempty budget-preserving exchange met the frozen constraints")
    objectives = {}
    for label, mask in (("shift54", old), ("candidate", chosen)):
        vector = mask.double()
        objectives[label] = torch.einsum("lhp,lhgpq,lhq->g", vector, matrices, vector).tolist()
    args.output.mkdir(parents=True, exist_ok=False)
    record = {**provenance, "new_teacher_forwards": 1, "teacher_forward_tokens_unique": count,
              "teacher_backwards": 0, "optimizer_steps": 0, "positions": boundaries,
              "analytical_seconds": elapsed, "fisher_relative_error": agreement, "mean_objective_relative_error": mean_error,
              "head_proposals": heads, "swaps": len(swaps), "group_objectives": objectives,
              "swapped_planes": [{"layer": layer + 1, "head": head + 1, "restore": i, "delete": j,
                                  "old_group_cost": before, "new_group_cost": after}
                                 for _, layer, head, i, j, before, after in swaps],
              "plan_sha256": sha256(args.plan), "script_sha256": sha256(__file__)}
    dump(args.output / "calibration.json", record)
    save_file({ALIAS: (~chosen).float(), "group_fisher": raw.contiguous()}, args.output / "plane_scores.safetensors")
    args.net_rows = plan["net_qk_rows"]
    args.seed = json.loads((paths["short_scores"].parent / "tailrankfisher512/mapping.json").read_text())["seed"]
    print("CALIBRATED", len(swaps), agreement, mean_error, objectives, flush=True)
    export_with_frozen_ffn(args, ALIAS, base, chosen, record, template, original)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=Path("reports/query_compact/query_group_swaps/plan.json"))
    parser.add_argument("--calibration", type=Path, default=Path("data/eval"))
    parser.add_argument("--device", default="cuda:6")
    run(parser.parse_args())
