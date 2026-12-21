"""Measure joint rotary-plane distortion after value aggregation and attention RMSNorm."""

import argparse
import json
import time
from pathlib import Path

import torch
from query_body_fisher import attention_derivatives, output_geometry
from query_calibration_diversity import digest
from query_history_correlated import chosen_score, normalized_gram
from query_history_cross_transfer import export_with_frozen_ffn
from query_plane_frontier import BASE_GAIN
from query_robust_head_groups import freeze_inputs
from safetensors.torch import load_file, save_file
from transformers.models.olmo3.modeling_olmo3 import apply_rotary_pos_emb

from drydistill.eval_data import read_jsonl, sha256
from drydistill.olmo_rope import olmo_layer_rope
from drydistill.query_compact import read_weights
from drydistill.single_probe import dump, load

ALIAS = "historycorrffn2048"


def projected_gram(response, geometry, begin):
    """Gram of head-specific value perturbations after O and the actual RMS Jacobian."""
    gram, radial, weighted_radial, radial_sq, energy, width = geometry
    end = begin + response.shape[1]
    energy = energy[begin:end]
    coefficient = (response * radial[:, begin:end, None]).sum(-1) / energy[None, :, None]
    weighted_projection = (response * weighted_radial[:, begin:end, None]).sum(-1)
    direct = (response @ gram[:, None]) @ response.mT
    cross = coefficient[..., None] * weighted_projection[..., None, :]
    correction = coefficient[..., None] * coefficient[..., None, :] * radial_sq[None, begin:end, None, None]
    return ((direct - cross - cross.mT + correction) * (width / energy)[None, :, None, None]).sum(1)


def layer_gram(block, state, embeddings, output, base, start, chunk):
    attn = block.self_attn
    heads, dim = attn.config.num_attention_heads, attn.head_dim
    length = output.shape[1]
    q, k, value = (state[label].reshape(1, length, heads, dim).transpose(1, 2) for label in ('q', 'k', 'v'))
    reference_q, reference_k = apply_rotary_pos_emb(q, k, *embeddings)
    removed = base.to(q.device).reshape(2, heads, 1, dim)
    kept_q, kept_k = apply_rotary_pos_emb(q.masked_fill(removed[0], 0), k.masked_fill(removed[1], 0), *embeddings)
    k0, k1 = kept_k[0].float().chunk(2, dim=-1)
    q0, q1 = kept_q[0].float().chunk(2, dim=-1)
    reference_q, reference_k, value = reference_q[0].float(), reference_k[0].float(), value[0].float()
    positions = torch.arange(length, device=q.device)
    geometry = output_geometry(output[0, start:], attn.o_proj, block.post_attention_layernorm, heads)
    total = q.new_zeros((heads, dim // 2, dim // 2), dtype=torch.float64)
    for index in positions[start:].split(chunk):
        visible = positions[None] <= index[:, None]
        if attn.sliding_window is not None:
            visible &= positions[None] > index[:, None] - attn.sliding_window
        logits = (reference_q[:, index] @ reference_k.mT) * attn.scaling
        p = logits.masked_fill(~visible, -torch.inf).softmax(-1)
        delta = (q0[:, index, None] * k0[:, None] + q1[:, index, None] * k1[:, None]) * attn.scaling
        _, response = attention_derivatives(p, delta, value)
        total += projected_gram(response, geometry, int(index[0]) - start).double()
    return ((total + total.mT) / (2 * (length - start))).cpu()


def capture_document(model, ids, base, start, chunk):
    grams, hooks = [], []
    try:
        for index, block in enumerate(model.model.layers):
            attn, state = block.self_attn, {}
            for name, module in (('q', attn.q_norm), ('k', attn.k_norm), ('v', attn.v_proj)):
                def capture(_module, _args, value, *, target=state, key=name):
                    target[key] = value
                hooks.append(module.register_forward_hook(capture))

            def measure(_module, _args, kwargs, result, *, target=state, layer=block, i=index):
                grams.append(layer_gram(layer, target, kwargs['position_embeddings'], result[0], base[i], start, chunk))
                target.clear()
            hooks.append(attn.register_forward_hook(measure, with_kwargs=True))
        with olmo_layer_rope(model):
            model.model(input_ids=torch.tensor([ids], device=model.device), use_cache=False)
    finally:
        for hook in hooks:
            hook.remove()
    return torch.stack(grams)


def scaled_document(gram, prior, eligible, low, high):
    diagonal = gram.diagonal(dim1=-2, dim2=-1).clamp_min(0)
    units = prior[eligible].sum() / diagonal[eligible].sum().clamp_min(1e-30)
    source = diagonal * units
    bounded = source.clamp(prior * low, prior * high)
    bounded = torch.where(source > 1e-30, bounded, prior)
    multiplier = (bounded / diagonal.clamp_min(1e-30)).sqrt()
    result = gram * multiplier[..., None, :] * multiplier[..., :, None]
    result.diagonal(dim1=-2, dim2=-1).copy_(bounded)
    return result


def verified_corpus(path, tokenizer, plan):
    if sha256(path) != plan['training_dataset_sha256']:
        raise ValueError('Frozen WikiText-2 training corpus changed')
    rows = {row['id']: row['text'] for row in read_jsonl(path) if row['id'] in plan['documents']}
    for name, fingerprint in plan['documents'].items():
        tokens = tokenizer.encode(rows[name], add_special_tokens=False).ids[:plan['length']]
        if len(tokens) != plan['length'] or digest(tokens) != fingerprint:
            raise ValueError(f'Frozen document tokens changed: {name}')
        yield name, tokens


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
    teacher, tokenizer = load('source', {'models': {'source': {'path': str(args.teacher)}}}, args.device)
    base = torch.stack([torch.stack([getattr(layer.self_attn, role + '_norm').weight.detach().cpu()
                                     for role in ('q', 'k')]) for layer in teacher.model.layers]).abs()
    base = base.reshape_as(old_base) < BASE_GAIN
    changed = (old_base != base).any(dim=(1, 3))
    baseline = load_file(paths['long_scores'])['covariance'].masked_fill(changed[..., None] | changed[..., None, :], 0)
    baseline = normalized_gram(baseline, prior)
    source_score, _, reproduced = chosen_score(baseline, prior, base, args.net_rows)
    if not torch.equal(reproduced, anchor) or not torch.equal(source_score.eq(0), anchor):
        raise ValueError('The original covariance objective no longer reproduces the frozen anchor')
    eligible = (~base).any(dim=3).all(dim=1)
    begin = time.monotonic()
    measured = []
    torch.set_float32_matmul_precision('highest')
    for name, ids in verified_corpus(Path(plan['training_corpus']), tokenizer, plan):
        raw = capture_document(teacher, ids, base, plan['length'] - plan['tail_queries'], plan['query_chunk'])
        if not torch.isfinite(raw).all():
            raise ValueError(f'Nonfinite projected Gram for {name}')
        measured.append(scaled_document(raw, prior, eligible, *plan['diagonal_bounds']))
        print(f'Measured {name} at {plan["length"]} tokens after {time.monotonic() - begin:.2f}s', flush=True)
    del teacher
    torch.cuda.empty_cache()
    output_gram = torch.stack(measured).mean(0)
    combined = (1 - plan['projected_weight']) * baseline + plan['projected_weight'] * output_gram
    score, _, candidate = chosen_score(combined, prior, base, args.net_rows)
    if torch.equal(candidate, anchor):
        raise ValueError('The projected objective produced no change in the physical mask')

    def costs(gram):
        return [float(torch.einsum('lhp,lhpq,lhq->', mask.double(), gram, mask.double()))
                for mask in (anchor, candidate)]

    record = {'plan_sha256': sha256(args.plan), 'seed': args.seed,
              'calibration_tokens': plan['length'] * len(measured), 'teacher_forwards': len(measured),
              'additional_unique_tokens_vs_anchor': plan['length'] * (len(measured) - 1), 'backward_steps': 0,
              'projected_by_document_before_after': [costs(gram) for gram in measured],
              'baseline_objective_before_after': costs(baseline), 'combined_before_after': costs(combined),
              'changed_planes': int((candidate != anchor).sum()), 'capture_seconds': time.monotonic() - begin}
    print('CANDIDATE', record, flush=True)
    args.output.mkdir(parents=True, exist_ok=False)
    dump(args.output / 'calibration.json', record)
    save_file({ALIAS: score.contiguous()}, args.output / 'plane_scores.safetensors')
    export_with_frozen_ffn(args, ALIAS, base, candidate, record, frozen, read_weights(args.teacher))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--device', default='cuda:3')
    run(parser.parse_args())
