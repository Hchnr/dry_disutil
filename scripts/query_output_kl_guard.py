"""Verify finite plane exchanges with exact batched end-to-end KL before exporting."""

import argparse
import json
import time
from pathlib import Path

import torch
from compression_nll import load_checkpoint
from query_body_fisher import RANK, export, load_masks, token_record
from query_output_kl_swaps import exchanges, projection_gates
from query_pair_reference import PAIR_FLOOR, select_planes
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer

from drydistill.eval_data import sha256
from drydistill.olmo_rope import olmo_layer_rope
from drydistill.single_probe import dump

BATCH = 8


def fitness(divergence):
    """Score mean and upper-quartile KL on each interleaved tail-query group."""
    groups = divergence.reshape(len(divergence), -1, 2).transpose(1, 2)
    return ((groups.mean(-1) + groups.topk(groups.shape[-1] // 4).values.mean(-1)) / 2).cpu()


def replay(model, tokens, target, base, proposals):
    costs = []
    calls = 0
    for lower in range(0, len(proposals), BATCH):
        candidate = torch.stack(proposals[lower:lower+BATCH])
        gates = (~candidate).float().to(model.device)
        with projection_gates(model, base, gates):
            output = model(tokens.expand(len(gates), -1), use_cache=False, logits_to_keep=len(target)).logits
        log_probability = output.float().log_softmax(dim=-1)
        kl = (target.exp() * (target - log_probability)).sum(-1)
        costs.append(fitness(kl))
        calls += 1
    return torch.cat(costs), calls


def exchanged(mask, restore, remove):
    changed = mask.clone()
    changed.flatten()[restore] = False
    changed.flatten()[remove] = True
    return changed


@torch.inference_mode()
def run(args):
    prior = json.loads((args.anchor / "mapping.json").read_text())
    baseline = json.loads((args.reference / "config.json").read_text())
    anchor_cfg = json.loads((args.anchor / "config.json").read_text())
    source = json.loads((args.teacher / "config.json").read_text())
    args.net_rows, args.seed = prior["net_qk_rows"], prior["seed"]
    if prior["variant"] != "tailrankfisher512" or prior["score_sha256"] != sha256(args.anchor_scores):
        raise ValueError("Unexpected anchor score or checkpoint")
    probe = json.loads((args.probed / "calibration.json").read_text())
    if probe["anchor_model_sha256"] != prior["model_sha256"]:
        raise ValueError("The gradient probe used a different anchor")
    evidence = load_file(args.probed / "plane_scores.safetensors")
    base, initial = evidence["base"], evidence["anchor"]
    priority = load_file(args.anchor_scores)["tailrankfisher512"]
    reconstructed, observed = select_planes(priority, base, args.net_rows, RANK)
    if not torch.equal(initial, observed) or not torch.equal(load_masks(anchor_cfg, base), reconstructed):
        raise ValueError("The gradient cache changed the actual anchor mask")
    proposal_limit = args.pairs_per_gradient or (256 if args.bound_priority else 64)
    prefix_limit = args.max_prefixes or (96 if args.bound_priority else 32)
    name = "swapguardbound512" if args.bound_priority else "swapguard512"
    all_pairs = {}
    for kind in ("mean", "risk"):
        _, pairs = exchanges(initial, base, priority, evidence[kind], (proposal_limit,), bound_priority=args.bound_priority)
        for restore, remove, _ in pairs:
            all_pairs.setdefault((restore, remove), kind)
    active = (~base).any(dim=3).all(dim=1)
    floor = (active & ~initial).sum(-1).clamp_max(PAIR_FLOOR)
    pairs, proposals = [], [initial]
    for restore, remove in all_pairs:
        changed = exchanged(initial, restore, remove)
        if ((active & ~changed).sum(-1) >= floor).all():
            pairs.append((restore, remove))
            proposals.append(changed)
    tokenizer = Tokenizer.from_file(str(args.teacher / "tokenizer.json"))
    ids, provenance = token_record(tokenizer, args.calibration, 512)
    if provenance["token_ids_sha256"]["512"] != probe["token_ids_sha256"]["512"]:
        raise ValueError("Unexpected calibration tokens")
    args.output.mkdir(parents=True, exist_ok=False)
    model = load_checkpoint(args.teacher, args.device)
    tokens = torch.tensor([ids], device=model.device)
    begin = time.monotonic()
    with olmo_layer_rope(model):
        target = model(tokens, use_cache=False, logits_to_keep=128).logits[0].float().log_softmax(-1)
        costs, calls = replay(model, tokens, target, base, proposals)
        anchor = costs[0]
        viable = torch.where((costs[1:] < anchor).all(dim=-1))[0]
        order = viable[costs[1:][viable].mean(-1).argsort(stable=True)].tolist()
        combinations, indices = [initial], []
        for index in order[:prefix_limit]:
            restore, remove = pairs[index]
            current = combinations[-1]
            if not current.flatten()[restore] or current.flatten()[remove]:
                continue
            updated = exchanged(current, restore, remove)
            if ((active & ~updated).sum(-1) >= floor).all():
                combinations.append(updated)
                indices.append(index)
        if len(combinations) > 1:
            joint, extra_calls = replay(model, tokens, target, base, combinations[1:])
            calls += extra_calls
            valid = torch.where((joint < anchor).all(dim=-1))[0]
            chosen = min(valid.tolist(), key=lambda index: float(joint[index].mean())) + 1 if len(valid) else 0
        else:
            joint, chosen = torch.empty(0, 2), 0
    provenance.update({
        "anchor_model_sha256": prior["model_sha256"], "proposal_score_sha256": sha256(args.probed / "plane_scores.safetensors"),
        "unique_calibration_tokens": 512, "scored_queries": 128, "forward_calls_for_exact_replay": calls,
        "prior_forward_calls": 2 + probe["new_masked_forward_passes"],
        "priority_ratio_bound": 2 if args.bound_priority else None, "candidate_pairs_per_gradient": proposal_limit,
        "combined_prefix_limit": prefix_limit,
        "number_of_masked_sequences_replayed": len(proposals) + len(combinations) - 1,
        "anchor_cost_by_query_group": anchor.tolist(), "gradient_pairs_proposed": len(all_pairs),
        "viable_single_swaps": len(viable), "combined_prefixes_evaluated": len(combinations) - 1,
        "chosen_exchanges": chosen, "chosen_cost_by_query_group": joint[chosen-1].tolist() if chosen else anchor.tolist(),
        "elapsed_seconds": time.monotonic() - begin,
    })
    dump(args.output / "calibration.json", provenance)
    print("REPLAY", json.dumps(provenance), flush=True)
    arrays = {"anchor": initial, "pairs": torch.tensor(pairs, dtype=torch.long), "single_costs": costs[1:],
              "combination_pair_indices": torch.tensor(indices, dtype=torch.long), "combination_costs": joint}
    if chosen:
        arrays[name] = (~combinations[chosen]).float()
    save_file({name: array.contiguous() for name, array in arrays.items()}, args.output / "plane_scores.safetensors")
    if not chosen:
        return
    score = arrays[name]
    mask, selected = select_planes(score, base, args.net_rows, RANK)
    if not torch.equal(selected, combinations[chosen]) or int(mask.sum()) != int(reconstructed.sum()):
        raise ValueError("The final mask differs from the exact replay")
    state = {name: tensor.detach().cpu().contiguous() for name, tensor in model.state_dict().items()}
    del model
    torch.cuda.empty_cache()
    usage = {"calibration_tokens": 512, "forward_passes": provenance["prior_forward_calls"] + 1 + calls,
             "backward_steps": 2}
    export(args, name, score, source, state, base, load_masks(baseline, base), provenance, usage)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher", type=Path, default=Path("data/models/olmo-base"))
    parser.add_argument("--calibration", type=Path, default=Path("data/eval"))
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--anchor", type=Path, required=True)
    parser.add_argument("--anchor-scores", type=Path, required=True)
    parser.add_argument("--probed", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:7")
    parser.add_argument("--bound-priority", action="store_true", help="Match only within the same power-of-two score bin")
    parser.add_argument("--pairs-per-gradient", type=int)
    parser.add_argument("--max-prefixes", type=int)
    args = parser.parse_args()
    if any(value is not None and value < 1 for value in (args.pairs_per_gradient, args.max_prefixes)):
        parser.error("Replay budgets must be positive")
    run(args)
