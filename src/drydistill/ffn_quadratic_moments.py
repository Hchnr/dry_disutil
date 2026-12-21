"""Weight-only Gaussian coordinates for SwiGLU reconstruction."""

import math

import torch


def gaussian_factor(covariance):
    covariance = covariance.double()
    symmetric = (covariance + covariance.T) * 0.5
    jitter = symmetric.diagonal().abs().mean().clamp_min(1e-20) * 1e-10
    for _ in range(5):
        trial = symmetric.clone()
        trial.diagonal().add_(jitter)
        factor, status = torch.linalg.cholesky_ex(trial)
        if status.item() == 0:
            return factor, float(jitter)
        jitter *= 100
    raise FloatingPointError("Cannot factor the FFN input covariance")


def covariance_subspace(factor, rank, seed):
    """Use power iteration in whitened coordinates, with no model inputs."""
    gen = torch.Generator(device=factor.device).manual_seed(seed)
    draw = torch.randn((len(factor), rank), dtype=factor.dtype, device=factor.device, generator=gen)
    basis, _ = torch.linalg.qr(draw, mode="reduced")
    for _ in range(4):
        basis, _ = torch.linalg.qr(factor.T @ (factor @ basis), mode="reduced")
    return basis


def swiglu_coordinates(gate, up, mean, factor, basis, nodes, weights):
    """Project onto constant, linear, and symmetric quadratic Gaussian features.

    Here x = mean + factor @ z with z standard normal. The lower-order
    coefficients are exact conditional integrals apart from quadrature error.
    The Hessian is projected only onto the chosen whitened subspace.
    """
    gate, up, mean = gate.double(), up.double(), mean.double()
    g_white, u_white = gate @ factor, up @ factor
    g_std = g_white.norm(dim=1).clamp_min(1e-12)
    g_std_up = (g_white * u_white).sum(1) / g_std
    g = (gate @ mean)[:, None] + g_std[:, None] * nodes
    u = (up @ mean)[:, None] + g_std_up[:, None] * nodes
    conditional_var = (u_white.square().sum(1) - g_std_up.square()).clamp_min(0)
    sigmoid = g.sigmoid()
    activation = g * sigmoid
    derivative = sigmoid + activation * (1 - sigmoid)
    curvature = sigmoid * (1 - sigmoid) * (2 + g * (1 - 2 * sigmoid))
    values = (activation * u) @ weights
    second = (activation.square() * (u.square() + conditional_var[:, None])) @ weights
    cg, cu = (derivative * u) @ weights, activation @ weights
    first = torch.cat((values[:, None], cg[:, None] * g_white + cu[:, None] * u_white), dim=1)

    cgg, cgu = (curvature * u) @ weights, derivative @ weights
    g_small, u_small = g_white @ basis, u_white @ basis
    i, j = torch.triu_indices(basis.shape[1], basis.shape[1], device=basis.device)
    gij = g_small[:, i] * g_small[:, j]
    guij = g_small[:, i] * u_small[:, j] + u_small[:, i] * g_small[:, j]
    hermite_scale = torch.full(i.shape, 1.0, device=i.device, dtype=gate.dtype)
    hermite_scale[i == j] = 1 / math.sqrt(2)
    quadratic = (cgg[:, None] * gij + cgu[:, None] * guij) * hermite_scale
    return first, torch.cat((first, quadratic), dim=1), second


def reconstruction_risk(features, second, down, keep, stored):
    """Evaluate all physical reconstructions in the very same surrogate."""
    innovation = (second - features.square().sum(1)).clamp_min(0)
    drop = torch.ones(len(features), dtype=torch.bool, device=features.device)
    drop[keep] = False
    original = down[:, keep].double()
    removed = down[:, drop].double()
    target = removed @ features[drop]
    lost_innovation = (removed.square() @ innovation[drop]).sum()
    change = stored.double() - original
    mismatch = (target - change @ features[keep]).square().sum()
    induced = (change.square() @ innovation[keep]).sum()
    before = target.square().sum() + lost_innovation
    return {
        "relative_risk": float((mismatch + lost_innovation + induced) / before.clamp_min(1e-24)),
        "stored_relative_step": float(change.norm() / original.norm().clamp_min(1e-24)),
        "deleted_correlated_share": float(target.square().sum() / before.clamp_min(1e-24)),
    }
