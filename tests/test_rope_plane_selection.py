import numpy as np
import torch

from drydistill.rope_plane_selection import allocate_quadratic, plane_gram
from drydistill.rope_repair import PhaseMoments


def test_centered_plane_products_match_explicit_positions():
    torch.manual_seed(77)
    query, key = (torch.randn(4, 5, dtype=torch.double) for _ in range(2))
    mean = torch.randn(5, dtype=torch.double)
    left = (torch.tensor([True, True, True, False]), torch.tensor([False, True, True, True]))
    right = (torch.tensor([True, False, True, True]), torch.tensor([True, True, False, True]))
    frequencies = torch.tensor([0.6, 0.11], dtype=torch.double)
    phase = PhaseMoments.causal(frequencies, length=9, window=4)
    lags = torch.arange(4, dtype=torch.double)
    weights = (9-lags) / (9-lags).sum()
    angles = lags[:, None] * frequencies.repeat(2)
    cosine = angles.cos()
    sine = angles.sin() * torch.tensor([1., 1., -1., -1.])
    estimated = plane_gram(query @ query.T, key @ key.T, key @ mean, phase,
                           (weights @ cosine, weights @ sine), *left, *right)

    def operators(keep):
        q = query * keep[0][:, None]
        k = key * keep[1][:, None]
        rotated = cosine[:, :, None] * k + sine[:, :, None] * k[phase.partner]
        return torch.stack([q[[i, i+2]].T @ rotated[:, [i, i+2], :] for i in range(2)], dim=1)

    a, b = operators(left), operators(right)
    a_mean, b_mean = a @ mean, b @ mean
    a_mean = a_mean - torch.einsum("l,lpd->pd", weights, a_mean)
    b_mean = b_mean - torch.einsum("l,lpd->pd", weights, b_mean)
    explicit = torch.einsum("l,lpij,lqij->pq", weights, a, b) + torch.einsum("l,lpd,lqd->pq", weights, a_mean, b_mean)
    torch.testing.assert_close(estimated, explicit)


def test_interactions_change_selection_while_respecting_the_exact_budget():
    head_vectors = np.array([[0.20, 0.0], [-0.40, 0.0], [0.0, 0.30], [0.0, 0.50]])
    gram = np.stack((head_vectors @ head_vectors.T, np.eye(4) * 50, np.eye(4) * 70))
    cost = np.ones((3, 4), dtype=np.int64)
    live = np.ones((3, 4), dtype=bool)
    select = allocate_quadratic(gram, np.zeros_like(cost), cost, live, budget=6, min_live=2, reserve=4)
    assert int(cost[select].sum()) == 6
    assert np.all((live & ~select).sum(1) >= 2)
    assert select[0].tolist() == [True, True, False, False]


def test_closing_step_spends_odd_budget_with_variable_row_costs():
    cost = np.array([[4, 2], [4, 3], [4, 1]], dtype=np.int64)
    gram = np.stack([np.eye(2)] * len(cost))
    select = allocate_quadratic(gram, np.zeros_like(cost), cost, np.ones_like(cost, dtype=bool),
                                budget=9, min_live=1)
    assert int(cost[select].sum()) == 9
    assert np.all(select.sum(1) <= 1)
