"""Fit bounded Q-norm gains on retained RoPE planes of a physical student."""

import argparse
import json
import time
from pathlib import Path

import torch
from compression_nll import load_checkpoint
from query_body_fisher import attention_derivatives, output_geometry
from query_layered_frontier import write_student
from query_projected_plane_gram import projected_gram, verified_corpus
from safetensors.torch import safe_open
from transformers.models.olmo3.modeling_olmo3 import apply_rotary_pos_emb

from drydistill.eval_data import sha256
from drydistill.olmo_rope import olmo_layer_rope
from drydistill.query_compact import read_weights
from drydistill.single_probe import dump, load

ALIAS = 'historycorrffn2048'


def fit_scales(gram, ridge, radius):
    """Regress the missing response onto the retained plane derivatives per head."""
    hessian = gram[..., :-1, :-1].clone()
    diagonal = hessian.diagonal(dim1=-2, dim2=-1)
    active = diagonal > 1e-25
    mean = diagonal.clamp_min(0).sum(-1) / active.sum(-1).clamp_min(1)
    diagonal.add_((mean * ridge).clamp_min(1e-25)[..., None])
    solution = torch.linalg.solve(hessian, gram[..., :-1, -1].unsqueeze(-1)).squeeze(-1)
    return 1 + solution.masked_fill(~active, 0).clamp(-radius, radius)


def layer_measure(block, state, hidden, position, student, begin, chunk, updated):
    attention = block.self_attn
    query_proj, key_proj, query_norm, key_norm = student
    width, heads = attention.head_dim, attention.config.num_attention_heads
    length = hidden.shape[1]

    def heads_view(tensor):
        return tensor.reshape(1, length, heads, width).transpose(1, 2)

    tq, tk = apply_rotary_pos_emb(heads_view(state['q']), heads_view(state['k']), *position)
    q_projected, student_key = query_proj(hidden), heads_view(key_norm(key_proj(hidden)))
    sq, sk = apply_rotary_pos_emb(heads_view(query_norm(q_projected)), student_key, *position)
    if updated is not None:
        original_gain = query_norm.weight.detach().clone()
        query_norm.weight.copy_(updated)
        try:
            repaired, _ = apply_rotary_pos_emb(heads_view(query_norm(q_projected)), student_key, *position)
        finally:
            query_norm.weight.copy_(original_gain)
        repaired = repaired[0].float()
    tq, tk, sq, sk, values = (tensor[0].float() for tensor in (tq, tk, sq, sk, heads_view(state['v'])))
    positions = torch.arange(length, device=hidden.device)
    scaling = attention.scaling
    planes = width // 2
    gram = torch.zeros((heads, planes + 1, planes + 1), dtype=torch.float64, device=hidden.device)
    losses = torch.zeros(2, dtype=torch.float64, device=hidden.device)

    def value_to_output(head_values):
        full = head_values.transpose(0, 1).flatten(1).to(attention.o_proj.weight.dtype)
        return attention.o_proj(full)

    def probabilities(query, key, visible):
        return ((query @ key.mT) * scaling).masked_fill(~visible, -torch.inf).softmax(-1)

    for index in positions[begin:].split(chunk):
        visible = positions[None] <= index[:, None]
        if attention.sliding_window is not None:
            visible &= positions[None] > index[:, None] - attention.sliding_window
        teacher_p = probabilities(tq[:, index], tk, visible)
        student_p = probabilities(sq[:, index], sk, visible)
        student_values = student_p @ values
        y0 = value_to_output(student_values)
        if updated is None:
            q0, q1 = sq[:, index].chunk(2, dim=-1)
            k0, k1 = sk.chunk(2, dim=-1)
            delta = (q0[..., None, :] * k0[:, None] + q1[..., None, :] * k1[:, None]) * scaling
            _, response = attention_derivatives(student_p, delta, values)
            target = teacher_p @ values - student_values
            responses = torch.cat((response, target.unsqueeze(-2)), dim=-2)
            geometry = output_geometry(y0, attention.o_proj, block.post_attention_layernorm, heads)
            gram += projected_gram(responses, geometry, 0).double()
        else:
            repaired_p = probabilities(repaired[:, index], sk, visible)
            norm = block.post_attention_layernorm
            target = norm(value_to_output(teacher_p @ values)).float()
            losses[0] += (norm(y0).float() - target).square().sum(dtype=torch.float64)
            losses[1] += (norm(value_to_output(repaired_p @ values)).float() - target).square().sum(dtype=torch.float64)
    result = (gram + gram.mT) * 0.5 if updated is None else losses
    return result.cpu() / (length - begin)


def capture(model, ids, modules, plan, repaired=None):
    hooks, measurements = [], []
    begin = len(ids) - plan['tail_queries']
    try:
        for i, block in enumerate(model.model.layers):
            attn, state = block.self_attn, {}
            for label, channel in (('q', attn.q_norm), ('k', attn.k_norm), ('v', attn.v_proj)):
                def save(_module, _args, output, *, key=label, captured=state):
                    captured[key] = output
                hooks.append(channel.register_forward_hook(save))

            def measure(_module, _args, kwargs, _output, *, target=state, layer=block, index=i):
                measurements.append(layer_measure(layer, target, kwargs['hidden_states'], kwargs['position_embeddings'],
                                                  modules[index], begin, plan['query_chunk'],
                                                  None if repaired is None else repaired[index]))
                target.clear()
            hooks.append(attn.register_forward_hook(measure, with_kwargs=True))
        with olmo_layer_rope(model):
            model.model(input_ids=torch.tensor([ids], device=model.device), use_cache=False)
    finally:
        for hook in hooks:
            hook.remove()
    return torch.stack(measurements)


@torch.inference_mode()
def run(args):
    plan = json.loads(args.plan.read_text())
    teacher_path, anchor, result = map(Path, (plan['teacher'], plan['anchor'], plan['artifact']))
    if result.exists():
        raise ValueError('Use an unoccupied export path')
    for path, field in ((teacher_path / 'config.json', 'teacher_config_sha256'),
                        (anchor / 'config.json', 'anchor_config_sha256'),
                        (anchor / 'mapping.json', 'anchor_mapping_sha256'),
                        (anchor / 'model.safetensors', 'anchor_model_sha256')):
        if sha256(path) != plan[field]:
            raise ValueError(f'Frozen model input changed: {path}')
    config = json.loads((anchor / 'config.json').read_text())
    teacher, tokenizer = load('source', {'models': {'source': {'path': str(teacher_path)}}}, args.device)
    student = load_checkpoint(anchor, args.device)
    modules = [(block.self_attn.q_proj, block.self_attn.k_proj, block.self_attn.q_norm, block.self_attn.k_norm)
               for block in student.model.layers]
    del student
    torch.cuda.empty_cache()
    torch.set_float32_matmul_precision('highest')
    docs = dict(verified_corpus(Path(plan['training_corpus']), tokenizer, plan))
    start = time.monotonic()
    observed = []
    for name in plan['fit_documents']:
        measured = capture(teacher, docs[name], modules, plan)
        mass = measured[..., -1, -1].sum()
        if not torch.isfinite(measured).all() or mass <= 0:
            raise ValueError(f'Invalid repair statistics on {name}')
        observed.append(measured / mass)
        print(f'Captured {name}, residual {float(mass):.8g}', flush=True)
    factors = fit_scales(torch.stack(observed).mean(0), plan['ridge'], plan['radius'])
    gains = []
    for (_, _, query_norm, _), factor in zip(modules, factors, strict=True):
        scale = torch.cat((factor, factor), dim=-1).flatten().to(query_norm.weight.device, torch.float32)
        gains.append((query_norm.weight.float() * scale).to(query_norm.weight.dtype))
    validation = capture(teacher, docs[plan['internal_validation_document']], modules, plan, gains)
    before, after = validation.sum(0).tolist()
    if not torch.isfinite(validation).all() or before <= 0:
        raise ValueError('Invalid hidden-state replay statistics')
    eligible = after <= before * (1 - plan['minimum_internal_replay_reduction'])
    quantiles = torch.tensor([0.0, 0.1, 0.5, 0.9, 1.0], dtype=factors.dtype)
    metadata = {'plan_sha256': sha256(args.plan), 'calibration_tokens': plan['length'] * len(docs),
                'teacher_forwards': len(docs), 'backward_steps': 0, 'fit_tokens': plan['length'] * len(observed),
                'internal_validation_loss_before_after': [before, after], 'internal_by_layer': validation.tolist(),
                'advance_to_dev': eligible, 'fit_seconds': time.monotonic() - start,
                'scale_quantiles': torch.quantile(factors.flatten(), quantiles).tolist()}
    result.mkdir(parents=True, exist_ok=False)
    dump(result / 'replay.json', metadata)
    print('REPLAY', {k: v for k, v in metadata.items() if k != 'internal_by_layer'}, flush=True)
    if not eligible:
        return
    saved = read_weights(anchor)
    edited = set()
    for i, gain in enumerate(gains):
        key = f'model.layers.{i}.self_attn.q_norm.weight'
        new = gain.cpu()
        if not torch.equal(saved[key] == 0, new == 0):
            raise ValueError('A pruned axis was restored')
        saved[key] = new
        edited.add(key)
    output = result / ALIAS
    model_sha256 = write_student(saved, config, teacher_path, output)
    parameters = sum(tensor.numel() for tensor in saved.values())
    with safe_open(anchor / 'model.safetensors', framework='pt', device='cpu') as old, safe_open(
        output / 'model.safetensors', framework='pt', device='cpu'
    ) as new:
        keys = old.keys()
        if keys != new.keys() or not all(
            torch.equal(old.get_tensor(key).view(torch.uint8), new.get_tensor(key).view(torch.uint8))
            for key in keys if key not in edited
        ):
            raise ValueError('Repair changed weights outside the intended Q gains')
    dump(output / 'mapping.json', {**metadata, 'model_sha256': model_sha256, 'parameters': parameters,
         'anchor_model_sha256': plan['anchor_model_sha256'], 'modified_q_norm_tensors': len(edited)})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--device', default='cuda:4')
    run(parser.parse_args())
