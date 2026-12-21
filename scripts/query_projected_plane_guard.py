"""Reallocate matching Q/K rows with a bounded original objective and three-document agreement."""

import argparse
import json
import time
from pathlib import Path

import torch
from query_history_correlated import chosen_score, normalized_gram
from query_history_cross_transfer import export_with_frozen_ffn
from query_plane_frontier import BASE_GAIN
from query_projected_plane_gram import ALIAS, capture_document, scaled_document, verified_corpus
from query_robust_head_groups import freeze_inputs, swap_cost
from safetensors.torch import load_file, save_file

from drydistill.eval_data import sha256
from drydistill.query_compact import read_weights
from drydistill.single_probe import dump, load


def guarded_swaps(anchor, combined, row_costs, eligible, prior, plan):
    """Trade whole planes with equal Q and K counts, independently within each head."""
    proposals = []
    total_base = 0.0
    for layer, head in anchor.any(-1).nonzero().tolist():
        matrices = combined[:, layer, head]
        before, after, old, new = swap_cost(matrices, anchor[layer, head])
        total_base += float(before[0])
        costs = row_costs[layer, :, head]
        same_qk = (costs[:, old, None] == costs[:, None, new]).all(0)
        same_liveness = eligible[layer, head, old, None] == eligible[layer, head, None, new]
        old_prior = prior[layer, head, old, None].clamp_min(1e-30)
        new_prior = prior[layer, head, None, new].clamp_min(1e-30)
        comparable = (old_prior / new_prior).log().abs() <= torch.tensor(plan['max_priority_ratio']).log()
        deltas = after - before[:, None, None]
        legal = (same_qk & same_liveness & comparable
                 & (deltas[0] <= before[0].clamp_min(0) * plan['max_head_prior_increase'])
                 & (deltas[1:] < -1e-15).all(0))
        for a, b in legal.nonzero().tolist():
            projected_gain = -float(deltas[1:, a, b].mean())
            prior_cost = float(deltas[0, a, b])
            proposals.append((projected_gain, prior_cost, layer, head, int(old[a]), int(new[b])))
    if total_base <= 0 or not proposals:
        raise ValueError('No original cost or no robust equal-width exchange')

    # Non-increasing prior moves free budget. Other moves use the largest gain per unit of original objective.
    proposals.sort(key=lambda x: (x[1] > 0, -(x[0] if x[1] <= 0 else x[0] / x[1]), *x[2:]))
    chosen, used, total_prior, accepted = anchor.clone(), set(), 0.0, []
    cap = total_base * plan['max_global_prior_increase']
    for gain, cost, layer, head, old, new in proposals:
        if (layer, head) in used or total_prior + cost > cap:
            continue
        chosen[layer, head, old] = False
        chosen[layer, head, new] = True
        used.add((layer, head))
        total_prior += cost
        accepted.append({'layer': layer, 'head': head, 'restored_plane': old, 'trimmed_plane': new,
                         'prior_delta': cost, 'mean_projected_reduction': gain})
        if len(accepted) == plan['max_swaps']:
            break
    if not accepted or not torch.equal((chosen[:, None] * row_costs).sum(-1), (anchor[:, None] * row_costs).sum(-1)):
        raise ValueError('Guarded swaps did not preserve every head and projection row count')
    return chosen, accepted, total_prior / total_base


@torch.inference_mode()
def run(args):
    plan = json.loads(args.plan.read_text())
    paths = freeze_inputs(plan)
    args.teacher, args.frozen_ffn, args.output = map(Path, (plan['teacher'], plan['anchor'], plan['artifact']))
    if args.output.exists():
        raise ValueError('Use a fresh artifact path')
    frozen = json.loads(paths['anchor_mapping'].read_text())
    args.net_rows, args.seed = frozen['net_qk_rows'], plan['seed']
    prior = load_file(paths['short_scores'])['tailrankfisher512'].double()
    anchor = load_file(paths['anchor_score'])[ALIAS].eq(0)
    old_base = load_file(paths['base_scores'])['base']
    model, tokenizer = load('source', {'models': {'source': {'path': str(args.teacher)}}}, args.device)
    base = torch.stack([torch.stack([getattr(layer.self_attn, role + '_norm').weight.detach().cpu()
                                     for role in ('q', 'k')]) for layer in model.model.layers]).abs()
    base = base.reshape_as(old_base) < BASE_GAIN
    changed = (old_base != base).any(dim=(1, 3))
    previous = load_file(paths['long_scores'])['covariance'].masked_fill(changed[..., None] | changed[..., None, :], 0)
    baseline = normalized_gram(previous, prior)
    _, _, reproduced = chosen_score(baseline, prior, base, args.net_rows)
    if not torch.equal(reproduced, anchor):
        raise ValueError('The prior objective does not reproduce the frozen physical anchor')
    eligible = (~base).any(dim=3).all(dim=1)
    start = time.monotonic()
    matrices = [baseline]
    torch.set_float32_matmul_precision('highest')
    for name, ids in verified_corpus(Path(plan['training_corpus']), tokenizer, plan):
        raw = capture_document(model, ids, base, plan['length'] - plan['tail_queries'], plan['query_chunk'])
        if not torch.isfinite(raw).all():
            raise ValueError(f'Nonfinite projected Gram for {name}')
        matrices.append(scaled_document(raw, prior, eligible, *plan['diagonal_bounds']))
        print(f'Measured {name} after {time.monotonic() - start:.2f}s', flush=True)
    del model
    torch.cuda.empty_cache()
    matrices = torch.stack(matrices)
    candidate, swaps, initial_change = guarded_swaps(anchor, matrices, (~base).sum(3), eligible, prior, plan)
    anchor_cost, candidate_cost = [torch.einsum('lhp,mlhpq,lhq->m', m.double(), matrices, m.double()).tolist()
                                   for m in (anchor, candidate)]
    change = candidate_cost[0] / anchor_cost[0] - 1
    if abs(initial_change - change) > 1e-9 or change > plan['max_global_prior_increase'] + 1e-10:
        raise ValueError('The exact global objective did not match the admitted swap costs')
    if not all(new < old for old, new in zip(anchor_cost[1:], candidate_cost[1:], strict=True)):
        raise ValueError('Projected objective did not improve on every fixed training input')
    record = {'plan_sha256': sha256(args.plan), 'seed': args.seed,
              'calibration_tokens': plan['length'] * len(plan['documents']),
              'teacher_forwards': len(plan['documents']), 'additional_unique_tokens_vs_anchor': 4096,
              'backward_steps': 0, 'original_objective_relative_change': change,
              'anchor_costs': anchor_cost, 'candidate_costs': candidate_cost,
              'changed_planes': int((candidate != anchor).sum()), 'swaps': swaps,
              'capture_seconds': time.monotonic() - start}
    print('CANDIDATE', {k: v for k, v in record.items() if k != 'swaps'}, flush=True)
    args.output.mkdir(parents=True, exist_ok=False)
    dump(args.output / 'calibration.json', record)
    save_file({ALIAS: (~candidate).float().contiguous()}, args.output / 'plane_scores.safetensors')
    export_with_frozen_ffn(args, ALIAS, base, candidate, record, frozen, read_weights(args.teacher))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--device', default='cuda:3')
    run(parser.parse_args())
