import sys
from pathlib import Path

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from olmo32b_vocab_joint_anchors import JointInput, bounded_gains
from olmo32b_vocab_context_metric import refit
from olmo32b_vocab_multi_anchors import MultiInput, fit_gains


def test_joint_gains_match_the_best_grid_solution_for_correlated_references():
    repeated = torch.tensor([[1., 0.8], [1., 0.8], [1., 0.8], [1., 0.8]])
    other = torch.tensor([[1., 0.], [0.5, 1.], [1., 0.], [1., 0.8]])
    target = torch.tensor([[2., -0.3], [0.8, 0.7], [-0.5, 0.2], [0.2, 0.16]])
    gains, _ = bounded_gains((target * repeated).sum(-1), (target * other).sum(-1),
                             repeated.square().sum(-1), other.square().sum(-1), (repeated * other).sum(-1))
    grid = torch.cartesian_prod(torch.linspace(0, 1, 257), torch.linspace(0, 1, 257))
    realized = target - gains[:, :1] * repeated - gains[:, 1:] * other
    all_errors = target[:, None, :] - grid[:, :1] * repeated[:, None, :] - grid[:, 1:] * other[:, None, :]
    assert gains.ge(0).all() and gains.le(1).all()
    assert (realized.square().sum(-1) <= all_errors.square().sum(-1).amin(-1) + 3e-5).all()

    n = repeated.square().sum(-1)
    expanded, _ = bounded_gains((target * repeated).sum(-1)[:, None],
                                (target * other).sum(-1)[:, None].expand(-1, 2), n[:, None],
                                other.square().sum(-1)[:, None], (repeated * other).sum(-1)[:, None])
    assert expanded[:, 0].equal(gains) and expanded[:, 1].equal(gains)


def test_joint_input_keeps_exact_rows_and_uses_both_ancestors():
    def weight(seq):
        return nn.Parameter(torch.tensor(seq, dtype=torch.bfloat16), requires_grad=False)

    net = JointInput(weight([[1, 2], [3, 4]]), weight([[2, 1]]), weight([[2, 0.25]]),
                     torch.tensor([1, 2, 0]), torch.tensor([1]), weight([0.5]), torch.tensor([0]))
    expected = torch.tensor([[[1, 2], [5.75, 4.5], [3, 4]]], dtype=torch.bfloat16)
    assert net(torch.tensor([[2, 1, 0]])).equal(expected)


def test_four_reference_coordinate_fit_matches_the_orthogonal_bounded_solution():
    refs = torch.eye(4).expand(2, -1, -1).contiguous()
    target = torch.tensor([[2., 0.125, -0.5, 0.75], [0.5, -0.125, 1.5, 1.]])
    assert fit_gains(target, refs, torch.zeros_like(target)).float().equal(target.clamp(0, 1))


def test_four_reference_input_decodes_extra_gains_after_the_basis_coefficients():
    def weight(seq):
        return nn.Parameter(torch.tensor(seq, dtype=torch.bfloat16), requires_grad=False)

    net = MultiInput(weight([[1, 2], [3, 4], [4, 0], [0, 2]]), weight([[2, 1]]),
                     weight([[2, 0.25, 0.5, 0.5]]), torch.tensor([1, 4, 0, 2, 3]),
                     torch.tensor([1]), weight([0.5]), torch.tensor([[0, 2, 3]]))
    expected = torch.tensor([[[1, 2], [7.75, 5.5], [3, 4]]], dtype=torch.bfloat16)
    assert net(torch.tensor([[2, 1, 0]])).equal(expected)


def test_metric_refit_keeps_directions_by_weighted_energy_at_fixed_rank():
    target = torch.tensor([[3., 0., 0.], [-3., 0., 0.], [0., 2., 0.], [0., -2., 0.], [0., 0., 1.]])
    metric = torch.diag(torch.tensor([1., 1., 16.]))
    basis, coefficients = refit(target, metric, rank=2)
    decoded = (coefficients @ basis).float()
    assert basis.dtype == coefficients.dtype == torch.bfloat16
    assert decoded[:, [0, 2]].equal(target[:, [0, 2]])
    assert not decoded[:, 1].any()
