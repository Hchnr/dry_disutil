import itertools
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from query_rms_rank_budget import allocate_ranks, fisher_cost


@pytest.mark.parametrize("window", [None, 3])
def test_fisher_rank_pair_cost_matches_explicit_attention_perturbation(window):
    generator = torch.Generator().manual_seed(8)
    query = torch.randn(2, 5, 3, generator=generator, dtype=torch.float64)
    key = torch.randn(2, 5, 3, generator=generator, dtype=torch.float64)
    q_error = torch.randn(5, 2, generator=generator, dtype=torch.float64) * 0.02
    k_error = torch.randn(5, 2, generator=generator, dtype=torch.float64) * 0.02
    scaling = 0.4
    scores = (query @ key.mT) * scaling
    offset = torch.arange(5)[:, None] - torch.arange(5)[None]
    visible = offset >= 0
    if window is not None:
        visible &= offset < window
    probability = scores.masked_fill(~visible, -torch.inf).softmax(-1)
    expected = torch.empty(2, 2, dtype=torch.float64)
    for q, k in itertools.product(range(2), repeat=2):
        delta = scores * (q_error[:, q, None] + k_error[:, k][None])
        mean = (probability * delta).sum(-1)
        expected[q, k] = ((probability * delta.square()).sum(-1) - mean.square())[:, 1:].mean()
    torch.testing.assert_close(fisher_cost(query, key, q_error, k_error, scaling, window, chunk=2), expected)


def test_rank_allocation_matches_exhaustive_search_with_fixed_row_budget():
    ranks = (1, 3, 5)
    costs = torch.rand(3, 3, 3, generator=torch.Generator().manual_seed(2), dtype=torch.float64)
    total = 18
    value, selected = allocate_ranks(costs, ranks, total)
    exhaustive = []
    for layout in itertools.product(range(3), repeat=6):
        if sum(ranks[index] for index in layout) == total:
            exhaustive.append(sum(float(costs[layer, *layout[2 * layer:2 * layer + 2]]) for layer in range(3)))
    assert sum(sum(pair) for pair in selected) == total
    assert value == min(exhaustive)
