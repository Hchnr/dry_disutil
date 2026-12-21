"""Fit a no-backprop readout transport for a physically compressed student."""

import argparse
import gc
import json
import time
from pathlib import Path

import torch
from compression_nll import load_checkpoint
from query_folded_kl_repair import grouped_log_probs, verify_inputs
from query_layered_frontier import write_student
from query_projected_plane_gram import verified_corpus
from safetensors.torch import safe_open
from tokenizers import Tokenizer
from torch.nn import functional as F

from drydistill.eval_data import sha256
from drydistill.olmo_rope import olmo_layer_rope
from drydistill.query_compact import read_weights
from drydistill.single_probe import dump

HEAD = 'lm_head.weight'
ALIAS = 'historycorrffn2048'


def capture(path, documents, count, device):
    net = load_checkpoint(path, device)
    if net.config.tie_word_embeddings:
        raise ValueError('This transport requires a separate output projection')
    with olmo_layer_rope(net):
        result = {
            name: net.model(input_ids=ids, use_cache=False).last_hidden_state[0, -count-1:-1]
            for name, ids in documents.items()
        }
    head = net.lm_head.weight.detach()
    del net
    gc.collect()
    torch.cuda.empty_cache()
    return result, head


def batches(documents, teacher, student, names, head, plan):
    count, chunk = plan['target_tokens'], plan['chunk']
    for name in names:
        labels = documents[name][0, -count:]
        for start in range(0, count, chunk):
            selection = slice(start, start + chunk)
            target = labels[selection]
            t_hidden, s_hidden = teacher[name][selection], student[name][selection]
            logits = F.linear(t_hidden, head).float()
            indices = logits.topk(plan['teacher_top'], dim=-1).indices
            logp = grouped_log_probs(logits, indices)
            probability = logits.gather(-1, target[:, None]).flatten() - logits.logsumexp(-1)
            yield name, s_hidden, t_hidden, target, indices, logp, probability


def weighted_bases(hidden, delta, weight, rank, ridge):
    """Reduce output residuals, then find coordinates that predict them from the student state."""
    sample = weight.sqrt()[:, None]
    weighted_error = delta * sample
    _, _, output = torch.pca_lowrank(weighted_error, q=rank + 8, niter=4, center=False)
    output = output[:, :rank].contiguous()
    features, target = hidden * sample, weighted_error @ output
    mass = weight.sum()
    covariance = features.T @ features / mass
    cross = features.T @ target / mass
    covariance.diagonal().add_(ridge * covariance.diagonal().mean())
    predicted = torch.cholesky_solve(cross, torch.linalg.cholesky(covariance))
    mapped = features @ predicted
    values, directions = torch.linalg.eigh(mapped.T @ mapped / mass)
    whiten = directions * (values.clamp_min(0) + ridge * values.mean()).clamp_min(1e-12).rsqrt()
    input_basis = predicted @ whiten
    reduced = features @ input_basis
    gram = reduced.T @ reduced / mass
    gram.diagonal().add_(ridge * gram.diagonal().mean())
    ridge_mix = torch.linalg.solve(gram, reduced.T @ target / mass)
    return input_basis, output, ridge_mix


def group_directions(logits, indices, projected_head):
    """Linearize the logits of the selected vocabulary entries and of their complement."""
    tail_logits = logits.scatter(-1, indices, -torch.inf)
    chosen = projected_head[indices]
    tail = tail_logits.softmax(-1) @ projected_head
    pooled = torch.cat((logits.gather(-1, indices), tail_logits.logsumexp(-1, keepdim=True)), dim=-1)
    return pooled.softmax(-1), torch.cat((chosen, tail[:, None, :]), dim=1)


def fisher_system(features, event_directions, student, teacher, weight):
    mean = (student[:, :, None] * event_directions).sum(dim=1, keepdim=True)
    directions = event_directions - mean
    jacobian = (features[:, None, :, None] * directions[:, :, None, :]).flatten(start_dim=2)
    design = (jacobian * (student * weight[:, None]).sqrt()[:, :, None]).flatten(end_dim=1)
    gradient = (weight[:, None] * (teacher - student)).flatten()
    return design.T @ design, jacobian.flatten(end_dim=1).T @ gradient


def confidence(log_probability):
    return log_probability.mul(0.5).exp()


def sample_weights(raw, confidence_mean, strength):
    return (1 - strength) + strength * raw / confidence_mean.clamp_min(1e-12)


def fit(documents, teacher, student, head, plan):
    names = plan['fit_documents']
    raw_confidence = {}
    for name, _, _, _, _, _, probability in batches(documents, teacher, student, names, head, plan):
        raw_confidence.setdefault(name, []).append(confidence(probability))
    confidence_means = {name: torch.cat(values).mean() for name, values in raw_confidence.items()}
    weights = torch.cat([sample_weights(torch.cat(raw_confidence[name]), confidence_means[name],
                                        plan['confidence_strength']) for name in names])
    hidden = torch.cat([student[name] for name in names]).float()
    delta = torch.cat([teacher[name] for name in names]).float() - hidden
    input_basis, output, ridge = weighted_bases(hidden, delta, weights, plan['rank'], plan['hidden_ridge'])
    rank = output.shape[1]
    system = torch.zeros(rank * rank, rank * rank, device=head.device)
    target = torch.zeros(rank * rank, device=head.device)
    projected = head.float() @ output
    for name, s, _, _, indices, teacher_logp, probability in batches(documents, teacher, student, names, head, plan):
        logits = F.linear(s, head).float()
        student_p, directions = group_directions(logits, indices, projected)
        weight = sample_weights(confidence(probability), confidence_means[name], plan['confidence_strength'])
        hessian, rhs = fisher_system(s.float() @ input_basis, directions, student_p, teacher_logp.exp(), weight)
        system.add_(hessian)
        target.add_(rhs)
    system.diagonal().add_(plan['fisher_ridge'] * system.diagonal().mean())
    mix = torch.cholesky_solve(target[:, None], torch.linalg.cholesky(system)).reshape(rank, rank)
    return input_basis, output, ridge, mix, confidence_means


def fold(head, input_basis, output, mix, maximum, max_head_norm):
    """Change the existing, untied BF16 head without adding factors or a bias to the checkpoint."""
    width = input_basis.shape[0]
    _, upper = torch.linalg.qr(input_basis @ mix, mode='reduced')
    norm = float(torch.linalg.matrix_norm(upper, ord=2))
    left = (head.float() @ output) @ mix.T
    gram = input_basis.T @ input_basis
    head_norm = float(head.float().norm())
    delta_norm = float(((left.T @ left) * gram).sum().clamp_min(0).sqrt())
    dose = min(1.0, maximum / max(norm, 1e-30), max_head_norm * head_norm / max(delta_norm, 1e-30))
    result = torch.empty_like(head)
    for first in range(0, len(head), width):
        section = slice(first, first + width)
        result[section] = head[section].float() + dose * (left[section] @ input_basis.T)
    return result, {'operator_norm': norm, 'relative_head_frobenius': delta_norm / head_norm,
                    'dose': dose, 'applied_operator_norm': norm * dose,
                    'applied_relative_head_frobenius': delta_norm * dose / head_norm}


def evaluate_probes(documents, teacher, student, head, compared, plan):
    results = {}
    for name, hidden, _, labels, indices, logp, _ in batches(documents, teacher, student, plan['probe_documents'], head, plan):
        metrics = results.setdefault(name, {alias: torch.zeros(5, device=head.device) for alias in compared})
        p = logp.exp()
        for alias, weight in compared.items():
            logits = F.linear(hidden, weight).float()
            candidate = grouped_log_probs(logits, indices)
            kl = (p * (logp - candidate)).sum(-1)
            nll = F.cross_entropy(logits, labels, reduction='none')
            teacher_confident = p[:, 0] >= plan['confidence_probe_gate']
            metrics[alias] += torch.stack((kl.sum(), nll.sum(), kl[teacher_confident].sum(),
                                          nll[teacher_confident].sum(), teacher_confident.sum()))
    summary = {}
    for name, compared_metrics in results.items():
        summary[name] = {}
        for alias, total in compared_metrics.items():
            kl, nll, confident_kl, confident_nll, n = total.tolist()
            summary[name][alias] = {'kl': kl / plan['target_tokens'], 'nll': nll / plan['target_tokens'],
                                     'teacher_confident_tokens': int(n), 'confident_kl': confident_kl / max(n, 1),
                                     'confident_nll': confident_nll / max(n, 1)}
    return summary


def export(teacher, anchor, root, head, result):
    config = json.loads((anchor / 'config.json').read_text())
    state = read_weights(anchor)
    state[HEAD] = head.cpu().contiguous()
    count = sum(weight.numel() for weight in state.values())
    if count != 6_860_128_256 or config['tie_word_embeddings']:
        raise ValueError('The output transport changed the fixed physical structure')
    folder = root / ALIAS
    fingerprint = write_student(state, config, teacher, folder)
    with safe_open(anchor / 'model.safetensors', framework='pt') as before, safe_open(
        folder / 'model.safetensors', framework='pt'
    ) as after:
        if before.keys() != after.keys() or any(
            not torch.equal(before.get_tensor(name).view(torch.uint8), after.get_tensor(name).view(torch.uint8))
            for name in before.keys() if name != HEAD
        ):
            raise ValueError('A non-head tensor changed during transport')
        original, modified = before.get_tensor(HEAD), after.get_tensor(HEAD)
        if original.dtype != modified.dtype or original.shape != modified.shape or torch.equal(original, modified):
            raise ValueError('Unexpected head export')
    dump(folder / 'mapping.json', {**result, 'parameters': count, 'model_sha256': fingerprint,
                                    'modified_parameters': [HEAD]})


@torch.inference_mode()
def run(args):
    plan = json.loads(args.plan.read_text())
    teacher_path, anchor = verify_inputs(plan)
    root = Path(plan['artifact'])
    if root.exists():
        raise ValueError('Use an unoccupied result directory')
    tokenizer = Tokenizer.from_file(str(teacher_path / 'tokenizer.json'))
    documents = {name: torch.tensor([ids], device=args.device) for name, ids in
                 verified_corpus(Path(plan['training_corpus']), tokenizer, plan)}
    if set(documents) != set(plan['fit_documents'] + plan['probe_documents']) or set(plan['fit_documents']).intersection(
        plan['probe_documents']
    ):
        raise ValueError('Training and probe sets must form a disjoint frozen partition')
    start = time.monotonic()
    torch.manual_seed(plan['seed'])
    torch.set_float32_matmul_precision('highest')
    teacher, head = capture(teacher_path, documents, plan['target_tokens'], args.device)
    student, original = capture(anchor, documents, plan['target_tokens'], args.device)
    if not torch.equal(head, original):
        raise ValueError('This experiment assumes the same intact teacher and student output projection')
    del original
    input_basis, output, ridge, mix, confidence_means = fit(documents, teacher, student, head, plan)
    caps = (plan['max_operator_norm'], plan['max_head_relative_norm'])
    corrected, dose = fold(head, input_basis, output, mix, *caps)
    baseline, baseline_dose = fold(head, input_basis, output, ridge, *caps)
    probe = evaluate_probes(documents, teacher, student, head, {'anchor': head, 'hidden_ridge': baseline,
                                                                'output_fisher': corrected}, plan)
    eligible = all(row['output_fisher']['kl'] <= row['anchor']['kl'] * (1 - plan['minimum_probe_kl_gain'])
                   and row['output_fisher']['nll'] <= row['anchor']['nll'] + plan['maximum_probe_nll_increase']
                   for row in probe.values())
    result = {'plan_sha256': sha256(args.plan), 'anchor_model_sha256': plan['anchor_model_sha256'],
              'anchor_mapping_sha256': plan['anchor_mapping_sha256'], 'probe': probe, 'advance_to_dev': eligible,
              'fitted_documents': len(plan['fit_documents']), 'distinct_input_tokens': len(documents) * plan['length'],
              'teacher_forwards': len(documents), 'student_forwards': len(documents), 'backward_steps': 0,
              'output_fisher_dose': dose, 'hidden_ridge_dose': baseline_dose,
              'fit_mean_sqrt_teacher_label_probability': {name: float(value) for name, value in confidence_means.items()},
              'seconds_before_export': time.monotonic() - start}
    root.mkdir(parents=True, exist_ok=False)
    dump(root / 'replay.json', result)
    print('PROBE', result, flush=True)
    if eligible:
        export(teacher_path, anchor, root, corrected, result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--device', default='cuda:4')
    run(parser.parse_args())
