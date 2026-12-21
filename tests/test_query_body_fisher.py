from pathlib import Path
from runpy import run_path
from types import SimpleNamespace

import pytest
import torch


@pytest.fixture()
def body_fisher(monkeypatch):
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    monkeypatch.syspath_prepend(str(scripts))
    return run_path(str(scripts / "query_body_fisher.py"))


def test_fisher_and_value_match_softmax_finite_difference(body_fisher):
    gen = torch.Generator().manual_seed(7)
    z = torch.randn(2, 3, 5, generator=gen, dtype=torch.float64)
    delta = torch.randn(2, 3, 5, 4, generator=gen, dtype=torch.float64)
    value = torch.randn(2, 5, 6, generator=gen, dtype=torch.float64)
    p = z.softmax(-1)
    fisher, covariance = body_fisher["attention_derivatives"](p, delta, value)
    eps = 1e-4
    changed = (z[..., None] + eps * delta).softmax(dim=2)
    kl = (p[..., None] * (p[..., None].log() - changed.log())).sum(dim=2)
    actual_covariance = ((changed - p[..., None]).transpose(2, 3) @ value[:, None]) / eps
    torch.testing.assert_close(2 * kl / eps**2, fisher, rtol=3e-4, atol=1e-7)
    torch.testing.assert_close(actual_covariance, covariance, rtol=8e-4, atol=5e-5)


def test_finite_plane_kl_matches_dense_softmax_change(body_fisher):
    logits = torch.tensor([[[6.0, 0.2, -0.5, -torch.inf]]], dtype=torch.float64)
    removed = torch.tensor([[[[6.0], [0.0], [0.0], [1.0]]]], dtype=torch.float64)
    p = logits.log_softmax(-1)
    value = body_fisher["attention_kl"](p, p.exp(), removed)
    q = (logits[..., None] - removed).log_softmax(2)
    expected = (p[..., :3, None].exp() * (p[..., :3, None] - q[..., :3, :])).sum(2)
    torch.testing.assert_close(value, expected)


def test_output_metric_matches_explicit_rms_jacobian(body_fisher):
    gen = torch.Generator().manual_seed(474)
    response = torch.randn(2, 3, 5, 2, generator=gen)
    hidden = torch.randn(3, 4, generator=gen)
    projection = SimpleNamespace(weight=torch.randn(4, 4, generator=gen))
    norm = SimpleNamespace(weight=torch.rand(4, generator=gen), variance_epsilon=1e-5)
    prepared = body_fisher["output_geometry"](hidden, projection, norm, 2)
    actual = body_fisher["output_metric"](response, prepared, 0, len(hidden))
    matrix = projection.weight.view(4, 2, 2).permute(1, 0, 2)
    out = response @ matrix.mT[:, None]
    total = hidden.square().sum(-1) + 4 * norm.variance_epsilon
    residual = out - (out * hidden[None, :, None]).sum(-1, keepdim=True) * hidden[None, :, None] / total[None, :, None, None]
    expected = (4 / total)[None, :, None] * (residual * norm.weight).square().sum(-1)
    torch.testing.assert_close(actual, expected)
