from types import SimpleNamespace

import torch

from scripts.fit_olmo31_sorting_activation_guard import ActivationReadoutMetric, ActivationWhitener


def test_double_metric_matches_complete_positive_definite_solve():
    generator = torch.Generator().manual_seed(8841)
    x = torch.randn(6, 5, generator=generator, dtype=torch.float64)
    priorities = torch.arange(1, 7, dtype=torch.float64)
    trace = 8.
    whiten = ActivationWhitener(x, priorities, trace)
    weighted = x * priorities.sqrt()[:, None]
    covariance = trace * weighted.T @ weighted / weighted.square().sum()
    metric_covariance = torch.eye(x.shape[1], dtype=x.dtype) + covariance
    q = whiten.transform(torch.eye(x.shape[1], dtype=x.dtype))
    assert torch.allclose(q @ metric_covariance @ q, torch.eye(x.shape[1], dtype=x.dtype), atol=1e-11)

    guard_gradients = torch.randn(3, 2, generator=generator, dtype=torch.float64)
    cache = SimpleNamespace(z=x, device=x.device, pair_beta=lambda indices, rivals: guard_gradients)
    metric = ActivationReadoutMetric(cache, [(i, 1, .5) for i in range(3)], 2., 1., whiten)
    c = torch.tensor([[1.25, -.5]], dtype=x.dtype)
    z = x[4:5]
    rhs = torch.tensor([.625], dtype=x.dtype)
    observed, _ = metric.solve(c, z, rhs)
    native_metric = torch.kron(torch.eye(c.shape[1], dtype=x.dtype), metric_covariance)
    observed_gradients = (metric.c[:, :, None] * x[:3, None, :]).flatten(1)
    native_metric += observed_gradients.T @ observed_gradients
    constraint = (c[:, :, None] * z[:, None, :]).flatten()
    direction = torch.linalg.solve(native_metric, constraint)
    expected = direction * rhs / (constraint @ direction)
    assert torch.allclose(observed.double().flatten(), expected, atol=2e-7, rtol=2e-6)
