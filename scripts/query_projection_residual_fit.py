"""Fit an in-place retained Q projection correction through a likelihood Jacobian."""

import argparse
import json
import time
from pathlib import Path

import torch
from compression_nll import load_checkpoint
from query_layered_frontier import write_student
from query_projected_plane_gram import verified_corpus
from safetensors.torch import safe_open
from transformers.models.olmo3.modeling_olmo3 import apply_rotary_pos_emb, rotate_half

from drydistill.eval_data import sha256
from drydistill.olmo_rope import olmo_layer_rope
from drydistill.query_compact import read_weights
from drydistill.single_probe import dump, load

ALIAS = 'historycorrffn2048'


def ridge(matrix, target, relative):
    """Solve a trace-scaled ridge system with arbitrary leading batch axes."""
    diag = matrix.diagonal(dim1=-2, dim2=-1)
    mean = diag.clamp_min(0).mean(-1)
    diag.add_((relative * mean).clamp_min(1e-15)[..., None])
    return torch.linalg.solve(matrix, target).contiguous()


def score_jacobian(keys, cos, sin, gains, raw, score, energy, scale):
    """Differentiate score rows with respect to the unnormalized query coordinates."""
    back = keys[:, None] * cos[None, :, None] - rotate_half(keys)[:, None] * sin[None, :, None]
    width = raw.shape[0] * raw.shape[-1]
    rms = (energy / width).sqrt()
    direct = back * (gains * scale / rms[None, :, None])[:, :, None, :]
    denominator = score[..., None] * (raw / energy[None, :, None])[:, :, None]
    return direct - denominator


def query_targets(keys, cos, sin, gains, raw, score, energy, target_score, probabilities, scaling, penalty, active):
    delta = target_score - score
    basis = score_jacobian(keys, cos, sin, gains, raw, score, energy, scaling)
    basis *= active[:, None, None]
    weighted = basis * probabilities[..., None]
    mean = weighted.sum(-2)
    quadratic = weighted.mT @ basis - mean[..., None] * mean[..., None, :]
    first = (weighted.mT @ delta[..., None]).squeeze(-1) - mean * (delta * probabilities).sum(-1)[..., None]
    solution = ridge(quadratic, first[..., None], penalty).squeeze(-1)
    return solution.transpose(0, 1).flatten(1)


def layer_measure(block, hidden, state, position, student, plan, repaired):
    attention = block.self_attn
    query_proj, key_proj, query_norm, key_norm = student
    length = hidden.shape[1]
    heads, dim = attention.config.num_attention_heads, attention.head_dim
    start = length - plan['tail_queries']

    def grouped(tensor):
        return tensor.reshape(1, length, heads, dim).transpose(1, 2)

    tq, tk = apply_rotary_pos_emb(grouped(state['q']), grouped(state['k']), *position)
    student_key = grouped(key_norm(key_proj(hidden)))
    raw = query_proj(hidden)
    q0, k0 = apply_rotary_pos_emb(grouped(query_norm(raw)), student_key, *position)
    if repaired is not None:
        original = query_proj.weight.detach().clone()
        query_proj.weight.copy_(repaired)
        try:
            q1, _ = apply_rotary_pos_emb(grouped(query_norm(query_proj(hidden))), student_key, *position)
        finally:
            query_proj.weight.copy_(original)
        q1 = q1[0].float()
    tq, tk, q0, k0, values = (x[0].float() for x in (tq, tk, q0, k0, grouped(state['v'])))
    raw = grouped(raw)[0].float()
    energy = raw.square().sum((0, 2)) + heads * dim * query_norm.variance_epsilon
    positions = torch.arange(length, device=hidden.device)
    gains = query_norm.weight.float().reshape(heads, 1, dim)
    active = torch.zeros(heads * dim, device=hidden.device, dtype=torch.bool)
    active[query_proj.keep] = True
    active = active.view(heads, dim)
    cos, sin = (tensor[0].float() for tensor in position)
    target_outputs = []
    loss = torch.zeros(2, device=hidden.device, dtype=torch.float64)

    def output(p):
        feature = (p @ values).transpose(0, 1).flatten(1).to(attention.o_proj.weight.dtype)
        return block.post_attention_layernorm(attention.o_proj(feature)).float()

    for index in positions[start:].split(plan['query_chunk']):
        visible = positions[None] <= index[:, None]
        if attention.sliding_window is not None:
            visible &= positions[None] > index[:, None] - attention.sliding_window
        scaling = attention.scaling
        score0 = (q0[:, index] @ k0.mT) * scaling
        source_score = (tq[:, index] @ tk.mT) * scaling
        p0 = score0.masked_fill(~visible, -torch.inf).softmax(-1)
        if repaired is None:
            delta = query_targets(k0, cos[index], sin[index], gains, raw[:, index], score0, energy[index],
                                  source_score, p0, scaling, plan['query_space_ridge'], active)
            target_outputs.append(delta.index_select(1, query_proj.keep))
        else:
            dense = output(source_score.masked_fill(~visible, -torch.inf).softmax(-1))
            score1 = (q1[:, index] @ k0.mT) * scaling
            p1 = score1.masked_fill(~visible, -torch.inf).softmax(-1)
            loss[0] += (output(p0) - dense).square().sum(dtype=torch.float64)
            loss[1] += (output(p1) - dense).square().sum(dtype=torch.float64)
    if repaired is not None:
        return loss.cpu() / (length - start)
    retained_raw = raw[:, start:].transpose(0, 1).flatten(1).index_select(1, query_proj.keep)
    return hidden[0, start:].float().cpu(), torch.cat(target_outputs).cpu(), retained_raw.cpu()


def capture(model, ids, modules, plan, candidate=None):
    measurements, hooks = [], []
    try:
        for layer, block in enumerate(model.model.layers):
            attention, state = block.self_attn, {}
            for name, module in (('q', attention.q_norm), ('k', attention.k_norm), ('v', attention.v_proj)):
                def save(_module, _args, value, *, key=name, captured=state):
                    captured[key] = value
                hooks.append(module.register_forward_hook(save))

            def observe(_module, _args, kwargs, _output, *, part=block, i=layer, captured=state):
                weights = None if candidate is None else candidate[i]
                measurements.append(layer_measure(part, kwargs['hidden_states'], captured, kwargs['position_embeddings'],
                                                  modules[i], plan, weights))
                captured.clear()
            hooks.append(attention.register_forward_hook(observe, with_kwargs=True))
        with olmo_layer_rope(model):
            model.model(input_ids=torch.tensor([ids], device=model.device), use_cache=False)
    finally:
        for hook in hooks:
            hook.remove()
    return measurements


def fit_projections(sets, modules, plan):
    repairs = []
    for layer, observations in enumerate(zip(*sets, strict=True)):
        x, target, raw = (torch.cat(parts) for parts in zip(*observations, strict=True))
        projection = modules[layer][0]
        x, target, raw = (tensor.to(projection.weight.device) for tensor in (x, target, raw))
        dual = ridge(x @ x.T, x, plan['hidden_space_ridge'])
        update = target.T @ dual
        raw_rms = raw.square().mean(0).sqrt()
        update_rms = (x @ update.T).square().mean(0).sqrt()
        factor = (plan['maximum_fit_row_rms_fraction'] * raw_rms / update_rms.clamp_min(1e-15)).clamp(max=1)
        weights = projection.weight.detach().clone()
        count = projection.keep.numel()
        weights[:count] = (weights[:count].float() + update * factor[:, None]).to(weights.dtype)
        repairs.append(weights)
    return repairs


@torch.inference_mode()
def run(args):
    plan = json.loads(args.plan.read_text())
    source, anchor, destination = map(Path, (plan['teacher'], plan['anchor'], plan['artifact']))
    if destination.exists():
        raise ValueError('Use a fresh artifact location')
    for path, key in ((source / 'config.json', 'teacher_config_sha256'), (anchor / 'config.json', 'anchor_config_sha256'),
                       (anchor / 'mapping.json', 'anchor_mapping_sha256'), (anchor / 'model.safetensors', 'anchor_model_sha256')):
        if sha256(path) != plan[key]:
            raise ValueError(f'Frozen input changed: {path}')
    config = json.loads((anchor / 'config.json').read_text())
    candidate_info = json.loads((anchor / 'mapping.json').read_text())
    teacher, tokenizer = load('source', {'models': {'source': {'path': str(source)}}}, args.device)
    student = load_checkpoint(anchor, args.device)
    modules = [(block.self_attn.q_proj, block.self_attn.k_proj, block.self_attn.q_norm, block.self_attn.k_norm)
               for block in student.model.layers]
    del student
    torch.cuda.empty_cache()
    torch.set_float32_matmul_precision('highest')
    docs = dict(verified_corpus(Path(plan['training_corpus']), tokenizer, plan))
    start = time.monotonic()
    sets = []
    for name in plan['fit_documents']:
        sets.append(capture(teacher, docs[name], modules, plan))
        print(f'Captured {name} after {time.monotonic() - start:.2f}s', flush=True)
    repaired = fit_projections(sets, modules, plan)
    validation = torch.stack(capture(teacher, docs[plan['internal_validation_document']], modules, plan, repaired))
    before, after = validation.sum(0).tolist()
    if not torch.isfinite(validation).all() or before <= 0:
        raise ValueError('Nonfinite or empty exact replay')
    proceed = after <= before * (1 - plan['minimum_internal_replay_reduction'])
    receipt = {'plan_sha256': sha256(args.plan), 'anchor_model_sha256': plan['anchor_model_sha256'],
               'teacher_forwards': len(docs), 'backward_steps': 0, 'calibration_tokens': plan['length'] * len(docs),
               'fit_tokens': plan['length'] * len(plan['fit_documents']),
               'cumulative_unique_tokens': plan['cumulative_unique_tokens'],
               'local_replay_before_after': [before, after], 'layerwise_local_replay': validation.tolist(),
               'advance_to_dev': proceed, 'elapsed_fit_and_replay': time.monotonic() - start}
    print('REPLAY', {key: value for key, value in receipt.items() if key != 'layerwise_local_replay'}, flush=True)
    destination.mkdir(parents=True, exist_ok=False)
    dump(destination / 'replay.json', receipt)
    if not proceed:
        return
    saved, edited = read_weights(anchor), set()
    for i, weights in enumerate(repaired):
        key = f'model.layers.{i}.self_attn.q_proj.weight'
        value = weights.cpu()
        count = modules[i][0].keep.numel()
        if not torch.equal(saved[key][count:].view(torch.uint8), value[count:].view(torch.uint8)):
            raise ValueError(f'Changed an RMS sketch row in layer {i}')
        saved[key] = value.contiguous()
        edited.add(key)
    parameters = sum(tensor.numel() for tensor in saved.values())
    if parameters != candidate_info['parameters']:
        raise ValueError('The intervention changed the physical parameter count')
    output = destination / ALIAS
    digest = write_student(saved, config, source, output)
    with safe_open(anchor / 'model.safetensors', framework='pt', device='cpu') as old, safe_open(
        output / 'model.safetensors', framework='pt', device='cpu'
    ) as new:
        keys = old.keys()
        if keys != new.keys() or not all(torch.equal(old.get_tensor(key).view(torch.uint8),
                                                    new.get_tensor(key).view(torch.uint8))
                                        for key in keys if key not in edited):
            raise ValueError('Changed a tensor outside physical Q projection')
    dump(output / 'mapping.json', {**receipt, 'model_sha256': digest, 'parameters': parameters,
         'modified_q_projection_tensors': len(edited)})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--device', default='cuda:4')
    run(parser.parse_args())
