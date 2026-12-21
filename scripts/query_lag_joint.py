"""One bounded, exact local-attention swap pass on a frozen 6% Q/K mask."""

import argparse
import json
import time
from pathlib import Path

import torch
from query_body_fisher import NET_ROWS, RANK, export, load_masks, select_planes, token_record
from safetensors.torch import load_file, save_file
from transformers.models.olmo3.modeling_olmo3 import apply_rotary_pos_emb

from drydistill.eval_data import sha256
from drydistill.olmo_rope import olmo_layer_rope
from drydistill.single_probe import dump, load


def geometry(query, keys, settings, window):
    lag = query[:, None] - keys[None, :]
    body = (lag > 0) & (keys[None, :] > 0)
    if window is not None:
        body &= lag < window
    near = lag <= settings["near_max_distance"]
    supports = torch.stack((body, body & near, body & ~near))
    if not supports.any(dim=-1).all():
        raise ValueError("Every scored query must have history in both distance bands")
    weight = torch.tensor(tuple(settings["objective_weights"].values()), device=query.device)
    return supports, weight


def exact_objective(reference, current, mask, weight):
    """Prepare the target and the gradient at the seeded joint deletion mask."""
    target = reference.float().unsqueeze(0).masked_fill(~mask, -torch.inf).log_softmax(-1)
    probability = target.exp()
    entropy = -torch.where(mask, probability * target, 0).sum(-1)
    student = current.float().unsqueeze(0).masked_fill(~mask, -torch.inf).softmax(-1)
    gradient = ((student - probability) * weight[:, None, None]).sum(0)
    return probability, entropy, gradient


def kl_batches(logits, mask, weight, probability, entropy):
    candidate = logits[:, None].masked_fill(~mask.unsqueeze(0), -torch.inf)
    normalizer = torch.logsumexp(candidate, -1)
    average = (logits[:, None] * probability[None]).sum(-1)
    return ((normalizer - average - entropy[None]) * weight[None, :, None]).sum(1)


def candidate_pairs(gradient, energy, costs, active, removed, shortlist, energy_limit):
    results = []
    for cost in range(1, 5):
        for live in (False, True):
            group = (costs == cost) & (active == live)
            restore = (group & removed).nonzero(as_tuple=True)[0]
            delete = (group & ~removed).nonzero(as_tuple=True)[0]
            if not len(restore) or not len(delete):
                continue
            restore = restore[gradient[restore].argsort(stable=True)[:shortlist]]
            delete = delete[gradient[delete].argsort(descending=True, stable=True)[:shortlist]]
            pairs = torch.cartesian_prod(restore, delete)
            movement = (energy[:, pairs[:, 0]] - energy[:, pairs[:, 1]]).abs().amax(0)
            results.append(pairs[movement <= energy_limit])
    return torch.cat(results) if results else costs.new_empty((0, 2), dtype=torch.long)


def head_trial(delta, target, current, mask, weight, eligible, energy, active, removed, settings):
    probability, entropy, gradient = exact_objective(target, current, mask, weight)
    baseline = kl_batches(current[None], mask, weight, probability, entropy)[0]
    source = torch.stack((baseline[0::2].mean(), baseline[1::2].mean()))
    sensitivity = (delta[:, 0::2] * gradient[None, 0::2]).sum((1, 2))
    pairs = candidate_pairs(sensitivity, energy, eligible, active, removed,
                            settings["shortlist_per_side"], settings["maximum_change_in_raw_row_energy_fraction"])
    if not len(pairs):
        return None, source, source, 0
    costs = []
    for pair in pairs.split(8):
        variant = current[None] + delta[pair[:, 0]] - delta[pair[:, 1]]
        loss = kl_batches(variant, mask, weight, probability, entropy)
        costs.append(torch.stack((loss[:, 0::2].mean(-1), loss[:, 1::2].mean(-1)), dim=-1))
    costs = torch.cat(costs)
    improvement = ((source - costs) / source.clamp_min(1e-6)).amin(-1)
    best = int(improvement.argmax())
    if float(improvement[best]) <= 1e-4:
        return None, source, source, len(pairs)
    return pairs[best].tolist(), source, costs[best], len(pairs)


def layer_trial(attn, normalized, position, base, seed, settings):
    _, length, width = normalized["q"].shape
    heads, dim = width // attn.head_dim, attn.head_dim
    device = normalized["q"].device
    queries = torch.arange(settings["query_start"], length, device=device)
    keys = torch.arange(length, device=device)
    mask, weight = geometry(queries, keys, settings, attn.sliding_window)
    q, k = [normalized[name].view(1, length, heads, dim).transpose(1, 2) for name in ("q", "k")]
    base = base.to(device)
    seed = seed.to(device)
    base_pair = base.view(2, heads, 1, dim)
    seed_pair = seed.view(2, heads, 1, dim)
    teacher_q, teacher_k = apply_rotary_pos_emb(q, k, *position)
    seed_q, seed_k = apply_rotary_pos_emb(q.masked_fill(seed_pair[0], 0), k.masked_fill(seed_pair[1], 0), *position)
    rq, rk = apply_rotary_pos_emb(q.masked_fill(base_pair[0], 0), k.masked_fill(base_pair[1], 0), *position)
    target = (teacher_q[0, :, queries].float() @ teacher_k[0].float().mT) * attn.scaling
    current = (seed_q[0, :, queries].float() @ seed_k[0].float().mT) * attn.scaling
    score_q = rq[0, :, queries].float().chunk(2, dim=-1)
    score_k = rk[0].float().chunk(2, dim=-1)
    remaining = ~base
    raw = torch.stack([w.weight.float().square().sum(-1).reshape(heads, 2, dim // 2)
                       for w in (attn.q_proj, attn.k_proj)])
    energy = (raw * remaining / raw.sum(dim=(1, 2, 3), keepdim=True)).sum(2)
    cost = remaining.sum(dim=(0, 2))
    originally_active = remaining.any(dim=2).all(dim=0)
    seed_extra = (seed & remaining).sum(dim=(0, 2))
    if ((seed_extra != 0) & (seed_extra != cost)).any():
        raise ValueError("The seed must remove a whole plane beyond baseline gain masking")
    selected = seed_extra > 0
    decisions = []
    for head in range(heads):
        plane_delta = sum(s[head, :, None] * t[head, None] for s, t in zip(score_q, score_k, strict=True))
        delta = plane_delta.permute(2, 0, 1).contiguous() * attn.scaling
        pair, before, after, candidates = head_trial(
            delta, target[head], current[head], mask, weight,
            cost[head], energy[:, head], originally_active[head], selected[head], settings,
        )
        record = {"head": head + 1, "proposed": candidates, "fit_before": float(before[0]), "fit_after": float(after[0]),
                  "guard_before": float(before[1]), "guard_after": float(after[1]), "swap": pair}
        if pair:
            restore, delete = pair
            selected[head, restore] = False
            selected[head, delete] = True
            record["matched_row_cost"] = int(cost[head, restore])
        decisions.append(record)
    revised = base | selected[None, :, None, :]
    if not torch.equal(revised.sum(dim=(0, 2, 3)), seed.sum(dim=(0, 2, 3))):
        raise ValueError("The swap violated the per-head original physical budget")
    return selected.cpu(), decisions


def calibrate(model, ids, base, seed, settings):
    decisions, masks, hooks = [], [], []
    for index, block in enumerate(model.model.layers):
        state = {}
        for name, norm in (("q", block.self_attn.q_norm), ("k", block.self_attn.k_norm)):
            def save(_mod, _args, result, *, part=name, target=state):
                target[part] = result
            hooks.append(norm.register_forward_hook(save))
        def analyze(attn, _args, kwargs, _result, *, index=index, target=state):
            selected, record = layer_trial(attn, target, kwargs["position_embeddings"], base[index], seed[index], settings)
            masks.append(selected)
            decisions.append({"layer": index + 1, "heads": record})
            target.clear()
            print("layer", index + 1, "accepted", sum(row["swap"] is not None for row in record), flush=True)
        hooks.append(block.self_attn.register_forward_hook(analyze, with_kwargs=True))
    try:
        with olmo_layer_rope(model):
            model.model(input_ids=torch.tensor([ids], device=model.device), use_cache=False)
    finally:
        for hook in hooks:
            hook.remove()
    return torch.stack(masks), decisions


@torch.inference_mode()
def run(args):
    plan = json.loads(args.plan.read_text())
    if plan["qk_rows_removed_net"] != NET_ROWS or plan["rank"] != RANK:
        raise ValueError("Expected the frozen 6% Q/K budget and rank9 compensation")
    seed_path = Path(plan["seed_checkpoint"])
    config = json.loads((args.teacher / "config.json").read_text())
    seed_config = json.loads((seed_path / "config.json").read_text())
    model, tokenizer = load("source", {"models": {"source": {"path": str(args.teacher)}}}, args.device)
    model.requires_grad_(False)
    ids, input_record = token_record(tokenizer, args.calibration, plan["prefix_tokens"])
    if (input_record["doc_id"], input_record["dataset_sha256"], input_record["token_ids_sha256"]["512"]) != (
        plan["calibration_article"], plan["training_sha256"], plan["token_ids_sha256"],
    ):
        raise ValueError("Calibration token fingerprint changed")
    base = load_file(args.prior_scores)["base"]
    seed = load_masks(seed_config, base)
    initial = json.loads((seed_path / "mapping.json").read_text())
    if initial["parameters"] != 6860128256 or int(seed.sum()) - 2 * len(seed) * RANK != NET_ROWS:
        raise ValueError("Seed weights differ from the fixed parameter budget")
    args.output.mkdir(parents=True, exist_ok=True)
    cuda = str(model.device).startswith("cuda")
    if cuda:
        torch.cuda.reset_peak_memory_stats(model.device)
    started = time.monotonic()
    final, audit = calibrate(model, ids, base, seed, plan)
    took = time.monotonic() - started
    score = (~final).double()
    verified, _ = select_planes(score, base, NET_ROWS, RANK)
    if not torch.equal(verified, base | final[:, None, :, None, :]):
        raise ValueError("The export routine changed the carefully matched final support")
    metadata = {
        **input_record, "code_sha256": sha256(__file__), "plan_sha256": sha256(args.plan),
        "seed_mapping_sha256": sha256(seed_path / "mapping.json"), "seed_model_sha256": initial["model_sha256"],
        "seed_calibration_forward_passes": initial["forward_passes"],
        "incremental_teacher_forward_passes": 1, "backward_steps": 0,
        "incremental_calibration_seconds": took, "incremental_calibration_peak_allocated_bytes":
            torch.cuda.max_memory_allocated(model.device) if cuda else None,
        "swaps": sum(h["swap"] is not None for layer in audit for h in layer["heads"]),
    }
    dump(args.output / "calibration.json", metadata)
    dump(args.output / "swaps.json", audit)
    save_file({"rank_score": score.contiguous(), "seed_mask": seed.contiguous(),
               "mask": verified.contiguous()}, args.output / "plane_scores.safetensors")
    weights = {name: value.cpu().contiguous() for name, value in model.state_dict().items()}
    del model
    if cuda:
        torch.cuda.empty_cache()
    cross6 = load_masks(json.loads((args.reference / "config.json").read_text()), base)
    export(args, "lagjoint512", score, config, weights, base, cross6, metadata)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher", type=Path, default=Path("data/models/olmo-base"))
    parser.add_argument("--calibration", type=Path, default=Path("data/eval"))
    parser.add_argument("--plan", type=Path, default=Path("reports/query_compact/lag_joint/plan.json"))
    parser.add_argument("--reference", type=Path, default=Path("/tmp/dry_disutil_20261218/query_layered_frontier/cross6"))
    parser.add_argument("--prior-scores", type=Path,
                        default=Path("/tmp/dry_disutil_20261218/query_body_fisher/plane_scores.safetensors"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:6")
    parser.set_defaults(seed=20261218, net_rows=NET_ROWS)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
