"""Test same-budget Q/K plane swaps selected on low-surprisal training history."""

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from query_body_fisher import load_masks, token_record
from query_calibration_diversity import digest
from query_history_correlated import normalized_gram
from query_history_cross_transfer import export_with_frozen_ffn
from query_plane_frontier import BASE_GAIN, projection_names
from query_robust_head_groups import ALIAS, freeze_inputs, swap_cost
from safetensors.torch import load_file, save_file
from transformers.models.olmo3.modeling_olmo3 import apply_rotary_pos_emb

from drydistill.eval_data import sha256
from drydistill.olmo_rope import olmo_layer_rope
from drydistill.query_compact import read_weights
from drydistill.single_probe import dump, load


def split_queries(losses, positions, width, count):
    """At query t use losses whose target tokens are strictly before t."""
    if int(positions.min()) <= width or int(positions.max()) > len(losses):
        raise ValueError("Query has insufficient scored history or lies outside the sequence")
    prefix = F.pad(losses.double().cumsum(0), (1, 0))
    ends = positions - 1
    scores = (prefix[ends] - prefix[ends - width]) / width
    rank = scores.argsort(stable=True)
    return positions[rank[:count]].sort().values, positions[rank[count:]].sort().values, scores


def body_covariance(query, key, retained_q, retained_k, scale, window, indices):
    """Compute the original body Fisher with an arbitrary fixed set of query positions."""
    heads, length, width = query.shape
    positions = torch.arange(length, device=query.device)
    indices = indices.to(query.device)
    count = width // 2
    totals = query.new_zeros((heads, count, count), dtype=torch.float64)
    k0, k1 = retained_k.chunk(2, dim=-1)
    for index in indices.split(8):
        visible = positions[None] <= index[:, None]
        if window is not None:
            visible &= positions[None] > index[:, None] - window
        body = visible & (positions[None] > 0) & (positions[None] < index[:, None])
        probability = ((query[:, index] @ key.mT) * scale).masked_fill(~visible, -torch.inf).softmax(-1)
        q0, q1 = retained_q[:, index].chunk(2, dim=-1)
        change = (q0[..., None, :] * k0[:, None] + q1[..., None, :] * k1[:, None]) * scale
        change *= body[None, :, :, None]
        weighted = (change * probability.sqrt()[..., None]).reshape(heads, -1, count)
        means = (change * probability[..., None]).sum(dim=-2)
        totals += (weighted.mT @ weighted).double() - (means.mT @ means).double()
    return totals / len(indices)


def measure(model, ids, base, plan):
    captures, handles = [], []

    def capture_layer(module):
        activations = {}

        def capture(kind):
            def receive(_, _args, output):
                activations[kind] = output.cpu()
            return receive

        def capture_rotation(layer, _, kwargs, _output):
            q, k = (activations.pop(role) for role in ("query", "key"))
            rotation = tuple(item.cpu() for item in kwargs["position_embeddings"])
            captures.append((q, k, rotation, layer.scaling, layer.sliding_window))

        return [module.q_norm.register_forward_hook(capture("query")),
                module.k_norm.register_forward_hook(capture("key")),
                module.register_forward_hook(capture_rotation, with_kwargs=True)]

    for block in model.model.layers:
        handles.extend(capture_layer(block.self_attn))
    inputs = torch.tensor([ids], device=model.device)
    positions = torch.arange(len(ids), device=model.device)[None]
    try:
        with olmo_layer_rope(model):
            hidden = model.model(input_ids=inputs, position_ids=positions, use_cache=False).last_hidden_state
    finally:
        for handle in handles:
            handle.remove()
    loss = torch.cat([F.cross_entropy(model.lm_head(src).float(), tgt, reduction="none").cpu()
                      for src, tgt in zip(hidden[0, :-1].split(128), inputs[0, 1:].split(128), strict=True)])
    first = len(ids) - plan["last_queries"]
    queries = torch.arange(first, len(ids))
    low, rest, surprise = split_queries(loss, queries, plan["rolling_past_targets"], plan["number_of_low_queries"])
    grams = []
    for idx, (q, k, rotation, scale, window) in enumerate(captures):
        heads = base.shape[2]
        q, k = [part.to(model.device).reshape(1, len(ids), heads, -1).transpose(1, 2) for part in (q, k)]
        rotation = tuple(item.to(model.device) for item in rotation)
        mask = base[idx].reshape(2, heads, 1, q.shape[-1]).to(model.device)
        kept = apply_rotary_pos_emb(q.masked_fill(mask[0], 0), k.masked_fill(mask[1], 0), *rotation)
        full = apply_rotary_pos_emb(q, k, *rotation)
        arrays = [item[0].float() for item in (*full, *kept)]
        gram = torch.stack([body_covariance(*arrays, scale, window, group) for group in (low, rest)], dim=1)
        grams.append(gram.cpu())
    if len(grams) != len(model.model.layers):
        raise ValueError("Expected a covariance for every layer")
    return torch.stack(grams), low, rest, surprise


def conditioned_objective(raw, prior, fraction, weight):
    expected = raw[..., 0, :, :] * fraction + raw[..., 1, :, :] * (1 - fraction)
    scales = (prior / expected.diagonal(dim1=-2, dim2=-1).clamp_min(1e-30)).sqrt()
    scaled = raw * scales[..., None, :, None] * scales[..., None, None, :] * weight
    const = torch.diag_embed(prior - weight * expected.diagonal(dim1=-2, dim2=-1) * scales.square())
    return scaled + const.unsqueeze(-3)


def select_swaps(matrices, prior, costs, eligible, fixed, population, plan):
    proposals = []
    balance = plan["low_group_weight_in_swap_objective"]
    priority_limit = torch.tensor(plan["max_priority_ratio"], dtype=prior.dtype).log()
    for layer, head in fixed.any(-1).nonzero().tolist():
        before, after, restore, remove = swap_cost(matrices[layer, head], fixed[layer, head])
        if not len(remove) or before[0] <= 0:
            continue
        head_prior = prior[layer, head].clamp_min(1e-30)
        log_ratio = (head_prior[restore, None].log() - head_prior[remove].log()).abs()
        budget = costs[layer, head]
        gain = balance * (before[0] - after[0]) + (1 - balance) * (before[1] - after[1])
        old_mean = population * before[0] + (1 - population) * before[1]
        new_mean = population * after[0] + (1 - population) * after[1]
        valid = (
            eligible[layer, head, remove][None, :] & (budget[restore, None] == budget[remove])
            & (log_ratio <= priority_limit) & (gain > 0)
            & (after[0] <= before[0] * (1 - plan["min_relative_low_group_drop"]))
            & (after[1] <= before[1] * (1 + plan["max_relative_complement_increase"]))
            & (new_mean <= old_mean * (1 + plan["max_relative_mean_group_increase"]))
        )
        if valid.any():
            i, j = divmod(int(gain.masked_fill(~valid, -torch.inf).argmax()), len(remove))
            proposals.append((-float(gain[i, j]), layer, head, int(restore[i]), int(remove[j]), before.tolist(),
                              after[:, i, j].tolist()))
    selected = fixed.clone()
    swaps = sorted(proposals)[:plan["max_swaps"]]
    for _, layer, head, restore, remove, *_ in swaps:
        selected[layer, head, restore], selected[layer, head, remove] = False, True
    return selected, swaps, len(proposals)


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
    n, tail = plan["unique_tokens"], plan["last_queries"]
    ids, provenance = token_record(tokenizer, args.calibration, n)
    if (provenance["doc_id"], provenance["dataset_sha256"], digest(ids[:512]), digest(ids[-tail:])) != (
        plan["training_doc"], plan["training_dataset_sha256"], plan["prefix512_sha256"], plan["tail128_sha256"]
    ):
        raise ValueError("The frozen training input or query IDs changed")
    torch.set_float32_matmul_precision("highest")
    now = time.monotonic()
    raw, low, rest, surprise = measure(teacher, ids, old_base, plan)
    elapsed = time.monotonic() - now
    fraction = len(low) / tail
    mean = raw[..., 0, :, :] * fraction + raw[..., 1, :, :] * (1 - fraction)
    agreement = float((mean - gram).norm() / gram.norm())
    if agreement > plan["max_group_score_reconstruction_relative_error"]:
        raise ValueError(f"Conditioned Fisher failed to reconstruct its frozen mean: {agreement}")
    del teacher
    torch.cuda.empty_cache()
    original = read_weights(args.teacher)
    cfg = json.loads(paths["anchor_config"].read_text())
    gains = torch.stack([torch.stack([original[name + "_norm.weight"] for name in group])
                         for group in projection_names(cfg["num_hidden_layers"])])
    base = gains.abs().reshape_as(old_base) < BASE_GAIN
    changed = (base != old_base).any(dim=(1, 3))
    affected = changed[..., :, None] | changed[..., None, :]
    raw = raw.masked_fill(affected.unsqueeze(-3), 0)
    if not torch.equal(load_masks(cfg, base), base | old[:, None, :, None, :]):
        raise ValueError("The saved mask differs from the physical template")
    matrices = conditioned_objective(raw, prior, fraction, plan["fisher_weight"])
    published = normalized_gram(gram.masked_fill(affected, 0), prior, plan["fisher_weight"])
    matrix_mean = matrices[..., 0, :, :] * fraction + matrices[..., 1, :, :] * (1 - fraction)
    mean_error = float((matrix_mean - published).norm() / published.norm())
    if mean_error > plan["max_group_score_reconstruction_relative_error"]:
        raise ValueError(f"The mean surrogate differs from the original policy: {mean_error}")
    costs = (~base).sum(dim=(1, 3))
    eligible = (~base).any(dim=3).all(dim=1)
    selected, swaps, heads = select_swaps(matrices, prior, costs, eligible, old, fraction, plan)
    if not torch.equal((selected * costs).sum(-1), (old * costs).sum(-1)) or not swaps:
        raise ValueError("No nonempty budget-preserving exchange met the frozen constraints")
    objectives = {}
    for label, mask in (("shift54", old), ("candidate", selected)):
        vector = mask.double()
        objectives[label] = torch.einsum("lhp,lhgpq,lhq->g", vector, matrices, vector).tolist()
    args.output.mkdir(parents=True, exist_ok=False)
    record = {**provenance, "new_teacher_forwards": 1, "teacher_forward_tokens_unique": n, "teacher_backwards": 0,
              "optimizer_steps": 0, "low_queries": low.tolist(), "complement_queries": rest.tolist(),
              "rolling_past_only_surprisal": surprise.tolist(), "analytical_seconds": elapsed,
              "fisher_relative_error": agreement, "mean_objective_relative_error": mean_error,
              "head_proposals": heads, "swaps": len(swaps), "group_objectives": objectives,
              "swapped_planes": [{"layer": layer + 1, "head": head + 1, "restore": i, "delete": j,
                                  "old_group_cost": before, "new_group_cost": after}
                                 for _, layer, head, i, j, before, after in swaps],
              "plan_sha256": sha256(args.plan), "script_sha256": sha256(__file__)}
    dump(args.output / "calibration.json", record)
    save_file({ALIAS: (~selected).float(), "conditional_fisher": raw.contiguous()}, args.output / "plane_scores.safetensors")
    args.net_rows = plan["net_qk_rows"]
    args.seed = json.loads((paths["short_scores"].parent / "tailrankfisher512/mapping.json").read_text())["seed"]
    print("CALIBRATED", len(swaps), agreement, mean_error, objectives, flush=True)
    export_with_frozen_ffn(args, ALIAS, base, selected, record, template, original)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=Path("reports/query_compact/query_surprisal_swaps/plan.json"))
    parser.add_argument("--calibration", type=Path, default=Path("data/eval"))
    parser.add_argument("--device", default="cuda:6")
    run(parser.parse_args())
