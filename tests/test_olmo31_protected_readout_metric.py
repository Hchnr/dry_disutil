from types import SimpleNamespace

import torch

from scripts.fit_olmo31_sorting_readout_metric import ReadoutMetric


def test_woodbury_margin_solution_matches_the_dense_protected_metric():
    generator = torch.Generator().manual_seed(51)
    raw_in = torch.randn(5, 4, generator=generator, dtype=torch.float64)
    raw_out = torch.randn(5, 3, generator=generator, dtype=torch.float64)
    cache = SimpleNamespace(device=torch.device("cpu"), z=raw_in, pair_beta=lambda ids, _: raw_out[ids])
    metric = ReadoutMetric(cache, [(i, 0, .5 * i) for i in range(5)], 16.0, 1.0)
    direction_in = torch.randn(1, 4, generator=generator, dtype=torch.float64)
    direction_out = torch.randn(1, 3, generator=generator, dtype=torch.float64)
    target = torch.tensor([.375], dtype=torch.float64)

    coefficient, _ = metric.solve(direction_out, direction_in, target)

    protected = (metric.c[:, :, None] * metric.z[:, None, :]).flatten(1)
    target_row = (direction_out[:, :, None] * direction_in[:, None, :]).flatten()[None, :]
    dense = torch.eye(12, dtype=torch.float64) + protected.T @ protected
    inverse = torch.linalg.solve(dense, target_row.T)
    expected = inverse * target / (target_row @ inverse)
    torch.testing.assert_close(coefficient.reshape(-1).double(), expected.flatten(), rtol=5e-6, atol=1e-8)
    torch.testing.assert_close((target_row @ coefficient.flatten().double()), target, rtol=5e-6, atol=1e-8)
