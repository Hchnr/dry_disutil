"""Find a feasible readout update that improves both frozen calibration domains."""

import argparse
import json
import time
from pathlib import Path

import torch
from query_output_fisher_transport import (
    batches,
    capture,
    confidence,
    evaluate_probes,
    export,
    fisher_system,
    fold,
    group_directions,
    sample_weights,
    verify_inputs,
    verified_corpus,
    weighted_bases,
)
from tokenizers import Tokenizer
from torch.nn import functional as F

from drydistill.eval_data import sha256
from drydistill.single_probe import dump


def unit_ball(curvature, gradient):
    """Maximize g·x - xᵀHx/2 over the unit sphere's interior and boundary."""
    values, vectors = torch.linalg.eigh((curvature + curvature.T) / 2)
    values = values.clamp_min(torch.finfo(values.dtype).eps)
    coords = vectors.T @ gradient
    if (coords / values).norm() <= 1:
        return vectors @ (coords / values)
    low, high = values.new_zeros(()), coords.norm()
    for _ in range(38):
        center = (low + high) / 2
        outside = (coords / (values + center)).square().sum() > 1
        low, high = torch.where(outside, center, low), torch.where(outside, high, center)
    return vectors @ (coords / (values + high))


def objective(system, gradient, point):
    return point @ (gradient - 0.5 * (system @ point))


def balanced_point(systems, gradients):
    """Optimize the lesser of two concave improvements via their one-dimensional dual."""
    def at(weight):
        curvature = systems[0].lerp(systems[1], weight)
        derivative = gradients[0].lerp(gradients[1], weight)
        point = unit_ball(curvature, derivative)
        gains = [float(objective(h, g, point)) for h, g in zip(systems, gradients, strict=True)]
        return point, gains, gains[1] - gains[0]

    low, high = 0.0, 1.0
    left, left_gains, left_slope = at(low)
    if left_slope >= 0:
        return left, left_gains, low
    right, right_gains, right_slope = at(high)
    if right_slope <= 0:
        return right, right_gains, high
    for _ in range(14):
        weight = (low + high) / 2
        point, gains, slope = at(weight)
        if slope < 0:
            low = weight
        else:
            high = weight
    return point, gains, weight


def fit_domains(documents, teacher, student, head, plan, domains):
    names = plan['fit_documents']
    confidence_by_doc = {}
    for name, _, _, _, _, _, p in batches(documents, teacher, student, names, head, plan):
        confidence_by_doc.setdefault(name, []).append(confidence(p))
    confidence_by_doc = {name: torch.cat(values) for name, values in confidence_by_doc.items()}
    strengths = plan['confidence_strength']
    weights = torch.cat([sample_weights(confidence_by_doc[x], confidence_by_doc[x].mean(), strengths) for x in names])
    hidden = torch.cat([student[name] for name in names]).float()
    residual = torch.cat([teacher[name] for name in names]).float() - hidden
    proposed, output, _ = weighted_bases(hidden, residual, weights, plan['rank'], plan['hidden_ridge'])
    inputs, _ = torch.linalg.qr(proposed, mode='reduced')
    rank = plan['rank']
    device = head.device
    projected = head.float() @ output
    systems = torch.zeros(2, rank * rank, rank * rank, device=device, dtype=torch.float64)
    gradients = torch.zeros(2, rank * rank, device=device, dtype=torch.float64)
    masses, losses = gradients.new_zeros(2), gradients.new_zeros(2)
    for name, hidden, _, _, indices, teacher_logp, label_logp in batches(documents, teacher, student, names, head, plan):
        logits = F.linear(hidden, head).float()
        p, directions = group_directions(logits, indices, projected)
        weight = sample_weights(confidence(label_logp), confidence_by_doc[name].mean(), strengths)
        hessian, rhs = fisher_system(hidden.float() @ inputs, directions, p, teacher_logp.exp(), weight)
        domain = domains[name]
        systems[domain] += hessian
        gradients[domain] += rhs
        masses[domain] += weight.sum()
        losses[domain] += ((teacher_logp.exp() * (teacher_logp - p.clamp_min(1e-30).log())).sum(-1) * weight).sum()

    head_metric = (projected.double().T @ projected.double()) / head.float().norm().double().square()
    identity = torch.eye(rank, device=device, dtype=torch.float64)
    ellipse = identity / plan['max_operator_norm']**2 + head_metric / plan['max_head_relative_norm']**2
    values, vectors = torch.linalg.eigh(ellipse)
    inverse = (vectors / values.sqrt()[None, :]) @ vectors.T
    coordinates = torch.kron(identity, inverse.contiguous())
    systems = coordinates @ systems @ coordinates / losses[:, None, None].clamp_min(1e-15)
    gradients = (gradients @ coordinates) / losses[:, None].clamp_min(1e-15)
    shrinkage = plan['fisher_ridge'] * systems.diagonal(dim1=-1, dim2=-2).mean(-1)
    systems.diagonal(dim1=-1, dim2=-2).add_(shrinkage[:, None])
    pooled = unit_ball(systems.mean(0), gradients.mean(0))
    balanced, gains, share = balanced_point(systems, gradients)
    expected = {'average': [float(objective(h, g, pooled)) for h, g in zip(systems, gradients, strict=True)],
                'balanced': gains, 'c4_dual_weight': share, 'teacher_domains': ['wikitext', 'c4'],
                'average_unit_ball_norm': float(pooled.norm()), 'balanced_unit_ball_norm': float(balanced.norm()),
                'domain_gradient_cosine': float(F.cosine_similarity(gradients[0], gradients[1], dim=0)),
                'training_weighted_kl': (losses / masses).tolist()}
    return inputs, output, (coordinates @ pooled).reshape(rank, rank).float(), (
        coordinates @ balanced).reshape(rank, rank).float(), expected


@torch.inference_mode()
def run(args):
    plan = json.loads(args.plan.read_text())
    teacher_path, anchor = verify_inputs(plan)
    root = Path(plan['artifact'])
    if root.exists():
        raise ValueError('Use an unoccupied result directory')
    tokenizer = Tokenizer.from_file(str(teacher_path / 'tokenizer.json'))
    docs = {name: torch.tensor([ids], device=args.device) for name, ids in
            verified_corpus(Path(plan['training_corpus']), tokenizer, plan)}
    provenance = json.loads(Path(plan['training_manifest']).read_text())
    domains = {row['id']: {'wiki': 0, 'web': 1}[row['domain']] for row in provenance['fit']}
    if set(plan['fit_documents']) != set(domains) or set(plan['probe_documents']).intersection(domains):
        raise ValueError('Bad fitting split or domain metadata')
    start = time.monotonic()
    torch.set_float32_matmul_precision('highest')
    torch.manual_seed(plan['seed'])
    teacher, head = capture(teacher_path, docs, plan['target_tokens'], args.device)
    student, original = capture(anchor, docs, plan['target_tokens'], args.device)
    if not torch.equal(head, original):
        raise ValueError('Compression must keep the original readout before the experiment')
    del original
    inputs, output, mean, robust, local = fit_domains(docs, teacher, student, head, plan, domains)
    caps = (plan['max_operator_norm'], plan['max_head_relative_norm'])
    average, average_dose = fold(head, inputs, output, mean, *caps)
    candidate, candidate_dose = fold(head, inputs, output, robust, *caps)
    probes = evaluate_probes(docs, teacher, student, head, {'anchor': head, 'mean': average, 'minimax': candidate}, plan)
    eligible = all(row['minimax']['kl'] <= row['anchor']['kl'] * (1 - plan['minimum_probe_kl_gain'])
                   and row['minimax']['nll'] <= row['anchor']['nll'] + plan['maximum_probe_nll_increase']
                   for row in probes.values())
    receipt = {'plan_sha256': sha256(args.plan), 'anchor_model_sha256': plan['anchor_model_sha256'],
               'anchor_mapping_sha256': plan['anchor_mapping_sha256'], 'probe': probes, 'advance_to_dev': eligible,
               'fitted_documents': len(plan['fit_documents']), 'distinct_input_tokens': len(docs) * plan['length'],
               'teacher_forwards': len(docs), 'student_forwards': len(docs), 'backward_steps': 0,
               'average_dose': average_dose, 'minimax_dose': candidate_dose, 'local_objective': local,
               'seconds_before_export': time.monotonic() - start}
    root.mkdir(parents=True, exist_ok=False)
    dump(root / 'replay.json', receipt)
    print('PROBE', receipt, flush=True)
    if eligible:
        export(teacher_path, anchor, root, candidate, receipt)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--device', default='cuda:4')
    run(parser.parse_args())
