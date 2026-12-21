import torch
from torch.nn import functional as F

from scripts import olmo3_swiglu_moment_interpolation as merge


def test_rank_one_moment_fit_matches_dense_gaussian_projection():
    dtype = torch.float64
    grid = merge.quadrature("cpu", dtype)
    anchor = tuple(torch.tensor([row], dtype=dtype) for row in (
        (0.3, 0., 0.), (0.8, -.05, .4), (.6, .4, -.3),
    ))
    think = tuple(torch.tensor([row], dtype=dtype) for row in (
        (0., 0.5, 0.), (.4, .55, -.3), (-.2, .65, .5),
    ))
    mix = tuple(torch.lerp(a, b, merge.ALPHA) for a, b in zip(anchor, think, strict=True))
    up, down, errors = merge.fit_channels(anchor, think, mix, grid)
    z, p = grid[:2]
    x = torch.cartesian_prod(z, z, z)
    weight = torch.cartesian_prod(p, p, p).prod(1)

    def output(block):
        gate, up, down = block
        return (F.silu(x @ gate.T) * (x @ up.T)) @ down

    signal = torch.lerp(output(anchor), output(think), merge.ALPHA)
    supported = F.silu(x @ mix[0].T) * x
    cov = supported.T @ (weight[:, None] * supported)
    cross = (signal.T * weight) @ supported
    eigenvalues, directions = torch.linalg.eigh(cov)
    whiten = (directions * eigenvalues.rsqrt()) @ directions.T
    u, s, vt = torch.linalg.svd(cross @ whiten)
    optimum = supported @ (u[:, :1] * s[0] @ vt[:1] @ whiten).T
    for score, predicted in zip(errors[:, 0], (torch.zeros_like(signal), output(mix), optimum,
                                               output((mix[0], up.double(), down.double()))), strict=True):
        direct = (weight[:, None] * (predicted - signal).square()).sum()
        torch.testing.assert_close(score, direct, atol=2e-8, rtol=1e-6)
    assert errors[3] < errors[1]


def test_identical_bf16_endpoints_recover_same_factors():
    rng = torch.Generator().manual_seed(73)
    block = tuple(torch.randn((4, 7), generator=rng).bfloat16().double() / 2 for _ in range(3))
    up, down, errors = merge.fit_channels(block, block, block, merge.quadrature("cpu", torch.float64))

    torch.testing.assert_close(up, block[1].bfloat16(), rtol=0, atol=0)
    torch.testing.assert_close(down, block[2].bfloat16(), rtol=0, atol=0)
    torch.testing.assert_close(errors[1:3], torch.zeros_like(errors[1:3]), rtol=0, atol=1e-12)
    torch.testing.assert_close(errors[3], torch.zeros_like(errors[3]), rtol=0, atol=1e-7)
