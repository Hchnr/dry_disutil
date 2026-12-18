import numpy as np
import pytest
import torch
import torch.nn.functional as F
from scipy.special import expit

from drydistill.kernel import pair_moments, even_moments, diagonal
from drydistill.single import (
    candidates,
    compress,
    folding,
    lila_split,
    rewrite,
    ridge_down,
    score_edges,
    selection,
)
from drydistill.single_probe import _screen, gram, weighted_gain


def layer(m=12, d=5):
    gen = torch.Generator().manual_seed(57)
    g, u, down = torch.randn((3, m, d), generator=gen).unbind()
    return g * 0.4, u, down.T


def output(x, g, u, d):
    return (F.silu(x @ g.T) * (x @ u.T)) @ d.T


def test_gate_sign_counterexample():
    plus = torch.ones(1, 1)
    a, b, ab = pair_moments(plus, plus, -plus, -plus, 32)
    assert (ab / b).item() == pytest.approx(0.26036012)
    assert a.item() == pytest.approx(1.190136038)
    assert all(x.item() == 0.75 for x in even_moments(plus, plus, -plus, -plus))
    _, _, same = pair_moments(plus, plus, plus, -plus, 32)
    torch.testing.assert_close(same, -a)


def test_quadrature_vs_direct_tensor_product():
    """Cross-check with independent 2D input quadrature, no conditioning."""
    g, u, _ = layer(4, 2)
    vals, weights = np.polynomial.hermite_e.hermegauss(45)
    grid = np.stack(np.meshgrid(vals, vals), axis=-1).reshape(-1, 2)
    v = grid @ g.numpy().T
    h = v * expit(v) * (grid @ u.numpy().T)
    ref = h.T @ ((np.outer(weights, weights).reshape(-1, 1) / (2 * np.pi)) * h)
    a, b, ab = pair_moments(g[:2], u[:2], g[2:], u[2:], 32, 1)
    np.testing.assert_allclose(ab.numpy(), np.diag(ref[:2, 2:]), rtol=1e-7, atol=1e-8)
    np.testing.assert_allclose(torch.cat((a, b)).numpy(), np.diag(ref), rtol=1e-7, atol=1e-8)
    torch.testing.assert_close(a, diagonal(g[:2], u[:2], 32))


def test_substitution_identity_and_inverse_scales():
    g, u, d = layer()
    x = torch.randn(32, g.shape[1])
    for scale in (-31.0, 0.01, 1.0, 2048.0):
        gs = torch.cat((g, g[:1]))
        us = torch.cat((u, u[:1] * scale))
        ds = torch.cat((d, d[:, :1] / scale), dim=-1)
        small = compress(gs, us, ds, len(g))
        assert {small[3]["src"][0], small[3]["dst"][0]} == {0, len(g)}
        torch.testing.assert_close(
            output(x, *small[:3]), output(x, gs, us, ds), rtol=1.0e-5, atol=1.0e-5
        )


def test_even_bound_and_scale_invariance():
    g, u, d = layer(45, 7)
    a, b = candidates(g, u, 17)
    e = score_edges(g, u, d, a, b, even=True)
    full = score_edges(g, u, d, a, b, order=32)
    assert (e.error < full.error + 1e-6).all()
    assert _screen(e, full, 1.0e-5)["wrong_best"] == 0
    v = torch.logspace(-6.0, 6.0, len(g))
    scaled = score_edges(g, u * v[:, None], d / v, a, b, order=32)
    torch.testing.assert_close(full.error, scaled.error, rtol=5.0e-6, atol=1.0e-8)
    assert torch.equal(full.allowed, scaled.allowed)


def test_calibrated_error_is_actual_output_loss():
    g, u, d = layer()
    x = torch.randn(80, g.shape[1])
    h = F.silu(x @ g.T) * (x @ u.T)
    a, b = candidates(g, u, 17)
    e = score_edges(g, u, d, a, b, gram=gram(h))
    plan = selection(g, u, d, e, len(g) - 1)
    small = rewrite(g, u, d, plan)
    actual = (output(x, *small) - output(x, g, u, d)).square().sum(1).mean()
    torch.testing.assert_close(actual.double(), e.error.min(), rtol=1e-4, atol=1e-6)
    pick = e.error.argmin(1)
    metrics, values = weighted_gain(e, pick, e.coefficient)
    assert (values >= 0).all()
    assert 0 <= metrics["weighted"] <= 1
    assert weighted_gain(e, pick, -e.coefficient)[0]["weighted"] < 0


def test_grail_ridge():
    g, u, d = layer()
    h = torch.randn(45, len(g))
    keep = torch.tensor([0, 2, 6, 9])
    out = ridge_down(d, gram(h), keep)
    z = h[:, keep].double()
    gram_z = z.T @ z
    a = gram_z + 0.01 * gram_z.diag().mean() * torch.eye(len(keep))
    reference = torch.linalg.solve(a, z.T @ h.double() @ d.T.double()).T
    torch.testing.assert_close(out.double(), reference, rtol=2.0e-6, atol=1.0e-7)


def test_shape_and_degenerate_cases():
    g, u, d = layer(8, 3)
    g[:] = 0
    zeros = pair_moments(g, u, g, u)
    assert all((k == 0).all() for k in zeros)
    smaller = compress(g, u, d, 4)
    assert torch.isfinite(smaller[2]).all()
    assert len(smaller[3]["keep"]) == 4
    assert len(set(smaller[3]["src"] + smaller[3]["dst"])) == 8
    with pytest.raises(ValueError):
        compress(g, u, d, 3)
    a, b = candidates(g, u, 0, 2, 3)
    assert not (a == b).any()
    assert all(row.unique().numel() == 5 for row in b)
    # Empty-cluster repair with identical features.
    folded = folding(g, g, d * 0, 4)
    assert folded[-1].unique().numel() == 4
    assert torch.isfinite(lila_split(g, rank=2, iterations=5)).all()


def test_seeded_candidates_and_baselines():
    g, u, d = layer(36, 6)
    a, b = candidates(g, u, 83)
    assert torch.equal(b, candidates(g, u, 83)[1])
    assert not torch.equal(b, candidates(g, u, 84)[1])
    assert torch.equal(a[:, 0], torch.arange(len(a)))
    assert lila_split(u, 5, 10).min() > 0
    a, b, c, labels = folding(g, u, d, 25)
    assert a.shape == b.shape == (25, 6)
    assert c.shape == (6, 25)
    for k in labels.unique():
        torch.testing.assert_close(a[k], g[labels == k].mean(0))
        torch.testing.assert_close(c[:, k], d[:, labels == k].sum(1))
