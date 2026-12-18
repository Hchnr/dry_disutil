"""Checks for the optional Hermite screening audit."""

import torch

from drydistill.kernel import pair_moments
from drydistill.single import candidates, score_edges
from drydistill.single_bound import intervals, screen


def test_hermite_cross_interval():
    gen = torch.Generator().manual_seed(91)
    g, u = torch.randn(2, 91, 8, generator=gen)
    g *= 0.15
    g[0], u[0] = 0, 0
    g[1] = -g[2]
    g[3] = g[2]
    g[4, 0] = 0
    g[5] = 0
    g[5, 0] = 1
    src, dst = candidates(g, u, 19, near=90)
    a, b, lo, hi = intervals(g, u, src, dst, 32)
    i, j = src.flatten(), dst.flatten()
    aa, bb, cross = pair_moments(g[i], u[i], g[j], u[j], 32)
    torch.testing.assert_close(a.flatten(), aa)
    torch.testing.assert_close(b.flatten(), bb)
    assert ((cross >= lo.flatten() - 1e-9) & (cross <= hi.flatten() + 1e-9)).all()


def test_screen_match():
    gen = torch.Generator().manual_seed(553)
    g, u, d = torch.randn(3, 128, 12, generator=gen)
    g *= 0.13
    weight = (g, u, d.T, None)
    src, dst = candidates(g, u, 83, near=12, random=20)
    dense = score_edges(g, u, d.T, src, dst, order=24).error.min(1)
    screened, n, _, _ = screen(weight, src, dst, 24, 1e-5)
    assert n < src.numel()
    torch.testing.assert_close(dense.values, screened.values)
    assert torch.equal(dense.indices, screened.indices)
