import math

import torch

from drydistill.ffn_quadratic_moments import swiglu_coordinates
from drydistill.weight_moments import quadrature


def test_swiglu_coordinates_match_direct_gaussian_quadrature():
    dtype = torch.float64
    gate = torch.tensor([[0.45, 0.18], [-0.21, 0.40]], dtype=dtype)
    up = torch.tensor([[0.23, -0.42], [0.33, 0.51]], dtype=dtype)
    mean = torch.tensor([0.12, -0.18], dtype=dtype)
    factor = torch.tensor([[1.1, 0.0], [0.27, 0.81]], dtype=dtype)
    nodes, weights = quadrature("cpu", dtype=dtype, order=32)
    first, expanded, second = swiglu_coordinates(gate, up, mean, factor, torch.eye(2, dtype=dtype), nodes, weights)

    joint = torch.cartesian_prod(nodes, nodes)
    mass = torch.outer(weights, weights).flatten()
    x = mean + joint @ factor.T
    actual = torch.nn.functional.silu(x @ gate.T) * (x @ up.T)
    z0, z1 = joint.T
    hermite = torch.stack((torch.ones_like(z0), z0, z1, (z0.square() - 1) / math.sqrt(2),
                           z0 * z1, (z1.square() - 1) / math.sqrt(2)), dim=1)
    direct = actual.T @ (mass[:, None] * hermite)

    torch.testing.assert_close(first, direct[:, :3], atol=2e-10, rtol=2e-10)
    torch.testing.assert_close(expanded, direct, atol=2e-10, rtol=2e-10)
    torch.testing.assert_close(second, (actual.square() * mass[:, None]).sum(0), atol=2e-10, rtol=2e-10)
