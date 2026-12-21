import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from query_output_fisher_transport import fisher_system, fold, group_directions
from query_output_trust_transport import balanced_point, unit_ball


def test_grouped_fisher_matches_exact_probability_derivatives_at_the_anchor():
    dtype = torch.float64
    features = torch.tensor([[1., -0.5], [0.3, 0.8]], dtype=dtype)
    output = torch.tensor([[1., 0.1], [0.2, -0.5], [0.3, 0.4], [-0.6, 0.9]], dtype=dtype)
    logits = torch.tensor([[1.0, 2.0, -0.8, -0.4], [2.0, 1.2, 0.1, -0.7]], dtype=dtype)
    indices = torch.tensor([[1, 2], [1, 0]])
    teacher = torch.tensor([[0.5, 0.3, 0.2], [0.7, 0.2, 0.1]], dtype=dtype)
    weights = torch.tensor([0.6, 1.1], dtype=dtype)
    start = torch.zeros(4, dtype=dtype)
    student, directions = group_directions(logits, indices, output)
    system, rhs = fisher_system(features, directions, student, teacher, weights)

    def cross_entropy(flat, target):
        updated = logits + features @ flat.reshape(2, 2) @ output.T
        p, _ = group_directions(updated, indices, output)
        return -((target * p.log()).sum(-1) * weights).sum()

    grad = torch.autograd.functional.jacobian(lambda x: cross_entropy(x, teacher), start)
    exact_fisher = torch.autograd.functional.hessian(lambda x: cross_entropy(x, student), start)
    torch.testing.assert_close(rhs, -grad)
    torch.testing.assert_close(system, exact_fisher)


def test_fold_matches_the_residual_transport_and_applies_the_operator_cap():
    generator = torch.Generator().manual_seed(23)
    head = torch.randn(7, 4, generator=generator)
    hidden = torch.randn(3, 4, generator=generator)
    in_basis = torch.randn(4, 2, generator=generator)
    out_basis, _ = torch.linalg.qr(torch.randn(4, 2, generator=generator), mode='reduced')
    mix = torch.randn(2, 2, generator=generator)
    folded, record = fold(head, in_basis, out_basis, mix, 0.2, 100.0)
    expected = (hidden + record['dose'] * hidden @ in_basis @ mix @ out_basis.T) @ head.T
    torch.testing.assert_close(hidden @ folded.T, expected)
    torch.testing.assert_close(torch.tensor(record['applied_operator_norm']), torch.tensor(0.2))


def test_unit_ball_solves_interior_and_boundary_with_the_same_positive_metric():
    identity = torch.eye(2, dtype=torch.float64)
    small = torch.tensor([0.2, -0.1], dtype=torch.float64)
    large = torch.tensor([3.0, 4.0], dtype=torch.float64)
    torch.testing.assert_close(unit_ball(identity, small), small)
    torch.testing.assert_close(unit_ball(identity, large), large / large.norm())


def test_minimax_preserves_a_common_direction_between_conflicting_domains():
    systems = torch.eye(2, dtype=torch.float64).repeat(2, 1, 1)
    gradients = torch.tensor([[2., 1.], [-2., 1.]], dtype=torch.float64)
    solution, gains, weight = balanced_point(systems, gradients)
    torch.testing.assert_close(solution, torch.tensor([0., 1.], dtype=torch.float64), atol=3e-4, rtol=1e-5)
    assert min(gains) >= 0.499
    assert abs(weight - 0.5) <= 1e-4
