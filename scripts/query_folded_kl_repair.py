"""Distill final logits into small Q/K updates that fold into the same compact weights."""

import argparse
import gc
import json
import time
from pathlib import Path

import torch
from compression_nll import load_checkpoint
from query_layered_frontier import write_student
from query_projected_plane_gram import verified_corpus
from safetensors.torch import safe_open
from tokenizers import Tokenizer
from torch import nn
from torch.nn import functional as F

from drydistill.eval_data import sha256
from drydistill.olmo_rope import olmo_layer_rope
from drydistill.query_compact import CompactProjection, read_weights
from drydistill.single_probe import dump

ALIAS = 'historycorrffn2048'


class RetainedUpdate(nn.Module):
    """Trainable low-rank residual restricted to the existing Q/K projection rows."""

    def __init__(self, projection, rank, generator):
        super().__init__()
        self.projection = projection
        count, width = projection.keep.numel(), projection.weight.shape[-1]
        device = projection.weight.device
        right = torch.randn(rank, width, generator=generator, device=device, dtype=torch.float32) / width ** 0.5
        self.right = nn.Parameter(right)
        self.left = nn.Parameter(torch.zeros(count, rank, device=device, dtype=torch.float32))
        self.reference_norm = projection.weight[:count].float().norm()

    def forward(self, hidden):
        basis = F.linear(hidden, self.right.to(hidden.dtype))
        change = F.linear(basis, self.left.to(hidden.dtype))
        return self.projection(hidden).index_add(-1, self.projection.keep, change)

    @torch.no_grad()
    def constrain(self, maximum):
        left_gram = self.left.T @ self.left
        right_gram = self.right @ self.right.T
        norm = (left_gram * right_gram).sum().clamp_min(0).sqrt()
        self.left.mul_((maximum * self.reference_norm / norm.clamp_min(1e-30)).clamp(max=1))

    @torch.no_grad()
    def fold(self):
        weight = self.projection.weight
        count = self.projection.keep.numel()
        weight[:count].copy_(weight[:count].float() + self.left @ self.right)
        return self.projection


def grouped_log_probs(logits, indices):
    """Return teacher top-token log probabilities plus one exact complement event."""
    normalizer = logits.logsumexp(-1, keepdim=True)
    chosen = logits.gather(-1, indices) - normalizer
    complement = logits.scatter(-1, indices, -torch.inf).logsumexp(-1, keepdim=True) - normalizer
    return torch.cat((chosen, complement), dim=-1)


def target_distribution(logits, labels, top_count):
    indices = logits.topk(top_count, dim=-1).indices
    log_probs = grouped_log_probs(logits, indices)
    nll = F.cross_entropy(logits, labels, reduction='none')
    # Give some additional weight to predictable training targets, with a uniform component.
    confidence = (-0.25 * nll).exp()
    token_weight = 0.5 + 0.5 * confidence / confidence.mean().clamp_min(1e-15)
    return indices.cpu(), log_probs.cpu(), token_weight.cpu()


def metrics(logits, labels, target, weighted):
    indices, teacher, weights = (item.to(logits.device) for item in target)
    student = grouped_log_probs(logits, indices)
    per_token = (teacher.exp() * (teacher - student)).sum(-1)
    divergence = (per_token * weights).mean() if weighted else per_token.mean()
    return divergence, F.cross_entropy(logits, labels)


def forward(model, ids, targets):
    hidden = model.model(input_ids=ids, use_cache=False).last_hidden_state[:, -targets-1:-1]
    return model.lm_head(hidden).squeeze(0).float(), ids[0, -targets:]


@torch.no_grad()
def teacher_cache(path, corpus, count, top, device):
    model = load_checkpoint(path, device)
    with olmo_layer_rope(model):
        result = {name: target_distribution(*forward(model, ids, count), top) for name, ids in corpus.items()}
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return result


@torch.no_grad()
def probe(model, corpus, teachers, names, count):
    model.eval()
    with olmo_layer_rope(model):
        return {name: [float(value) for value in metrics(*forward(model, corpus[name], count), teachers[name], False)]
                for name in names}


def attach(model, rank, seed):
    generator = torch.Generator(device=model.device).manual_seed(seed)
    updates = {}
    for i, block in enumerate(model.model.layers):
        for side in ('q_proj', 'k_proj'):
            projection = getattr(block.self_attn, side)
            if not isinstance(projection, CompactProjection):
                raise TypeError('This study requires physical compact projections on all layers')
            layer = RetainedUpdate(projection, rank, generator)
            setattr(block.self_attn, side, layer)
            updates[i, side] = layer
    return updates


def train(model, updates, corpus, teachers, plan):
    fit = plan['fit_documents']
    parameters = [weight for adapter in updates.values() for weight in (adapter.right, adapter.left)]
    optimizer = torch.optim.AdamW(parameters, lr=plan['learning_rate'], weight_decay=0.0)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    model.enable_input_require_grads()
    model.train()
    log = []
    try:
        with olmo_layer_rope(model):
            for epoch in range(plan['epochs']):
                order = fit[epoch:] + fit[:epoch]
                for name in order:
                    optimizer.zero_grad(set_to_none=True)
                    kl, nll = metrics(*forward(model, corpus[name], plan['target_tokens']), teachers[name], True)
                    if not torch.isfinite(kl):
                        raise ValueError(f'Nonfinite calibration KL for {name}')
                    kl.backward()
                    torch.nn.utils.clip_grad_norm_(parameters, plan['max_gradient_norm'], error_if_nonfinite=True)
                    optimizer.step()
                    for adapter in updates.values():
                        adapter.constrain(plan['max_projection_relative_update'])
                    record = {'step': len(log) + 1, 'document': name, 'kl': float(kl.detach()), 'nll': float(nll.detach())}
                    log.append(record)
                    print('STEP', record, flush=True)
        optimizer.zero_grad(set_to_none=True)
    finally:
        model.disable_input_require_grads()
        model.gradient_checkpointing_disable()
    return log


@torch.no_grad()
def export(anchor, result, teacher, model, changed, receipt):
    state = read_weights(anchor)
    configuration = json.loads((anchor / 'config.json').read_text())
    for key, tensor in changed.items():
        state[key] = tensor
    count = sum(t.numel() for t in state.values())
    if count != 6_860_128_256 or count != sum(p.numel() for p in model.parameters()):
        raise ValueError('Low rank factors survived physical folding')
    folder = result / 'historycorrffn2048'
    fingerprint = write_student(state, configuration, teacher, folder)
    with safe_open(anchor / 'model.safetensors', framework='pt', device='cpu') as original, safe_open(
        folder / 'model.safetensors', framework='pt', device='cpu'
    ) as folded:
        keys = original.keys()
        if keys != folded.keys():
            raise ValueError('Physical tensor names changed')
        for key in keys:
            left, right = original.get_tensor(key), folded.get_tensor(key)
            if key in changed:
                layer, branch = key.split('.')[2:6:2]
                side = 'compact_query' if branch == 'q_proj' else 'compact_key'
                keep = len(configuration[side][int(layer)]['keep'])
                left, right = left[keep:], right[keep:]
            if not torch.equal(left.view(torch.uint8), right.view(torch.uint8)):
                raise ValueError(f'Changed a frozen tensor or RMS sketch: {key}')
    dump(folder / 'mapping.json', {**receipt, 'parameters': count, 'modified_projections': len(changed),
                                    'model_sha256': fingerprint})


def verify_inputs(plan):
    teacher, anchor = (Path(plan[key]) for key in ('teacher', 'anchor'))
    for path, name in ((teacher / 'config.json', 'teacher_config_sha256'), (anchor / 'config.json', 'anchor_config_sha256'),
                       (anchor / 'mapping.json', 'anchor_mapping_sha256'), (anchor / 'model.safetensors', 'anchor_model_sha256'),
                       (Path(plan['training_manifest']), 'training_manifest_sha256')):
        if sha256(path) != plan[name]:
            raise ValueError(f'Frozen input changed: {path}')
    return teacher, anchor


def run(args):
    plan = json.loads(args.plan.read_text())
    teacher_path, anchor = verify_inputs(plan)
    result = Path(plan['artifact'])
    if result.exists():
        raise ValueError('Use an unoccupied result directory')
    tokenizer = Tokenizer.from_file(str(teacher_path / 'tokenizer.json'))
    docs = {name: torch.tensor([ids], device=args.device) for name, ids in
            verified_corpus(Path(plan['training_corpus']), tokenizer, plan)}
    start = time.monotonic()
    torch.set_float32_matmul_precision('highest')
    teachers = teacher_cache(teacher_path, docs, plan['target_tokens'], plan['teacher_top'], args.device)
    model = load_checkpoint(anchor, args.device).requires_grad_(False)
    before = probe(model, docs, teachers, plan['probe_documents'], plan['target_tokens'])
    updates = attach(model, plan['rank'], plan['seed'])
    steps = train(model, updates, docs, teachers, plan)
    changed = {}
    for (layer, side), adapter in updates.items():
        projection = adapter.fold()
        setattr(model.model.layers[layer].self_attn, side, projection)
        changed[f'model.layers.{layer}.self_attn.{side}.weight'] = projection.weight.detach().cpu().contiguous()
    del updates
    torch.cuda.empty_cache()
    after = probe(model, docs, teachers, plan['probe_documents'], plan['target_tokens'])
    eligible = all(after[name][0] <= before[name][0] * (1 - plan['minimum_probe_relative_kl_improvement'])
                   and after[name][1] <= before[name][1] + plan['maximum_probe_nll_increase']
                   for name in plan['probe_documents'])
    receipt = {'plan_sha256': sha256(args.plan), 'template_mapping_sha256': plan['anchor_mapping_sha256'],
               'anchor_model_sha256': plan['anchor_model_sha256'], 'teacher_forwards': len(docs),
               'teacher_tokens': plan['length'] * len(docs), 'unique_tokens': plan['length'] * len(docs),
               'student_forward_input_tokens_before_checkpoint_recomputation': plan['length'] * (len(steps) + 2 * len(before)),
               'student_backward_steps': len(steps), 'probe_before_and_after': {name: (before[name], after[name]) for name in before},
               'advance_to_dev': eligible, 'seconds': time.monotonic() - start}
    result.mkdir(parents=True, exist_ok=False)
    dump(result / 'replay.json', receipt)
    dump(result / 'steps.json', steps)
    print('PROBE', receipt, flush=True)
    if eligible:
        export(anchor, result, teacher_path, model, changed, receipt)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--device', default='cuda:4')
    run(parser.parse_args())
