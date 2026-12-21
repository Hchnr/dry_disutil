"""Minimum-norm FFN updates subject to one-sided competition constraints."""

import torch
from scipy.linalg import solve_triangular
from scipy.optimize import nnls


def margin_floor_update(x, projected, input_norms, readout_gradient, lower_change, ridge):
    """Solve the nonnegative dual of the minimum-norm margin floor problem."""
    direction = readout_gradient.double()
    norms = direction.norm(dim=-1).clamp_min(1e-12)
    direction = direction / norms[:, None]
    gram = x @ projected.T
    kernel = (gram + gram.T) * .5 * (direction @ direction.T)
    kernel.diagonal().add_(ridge * kernel.diagonal().mean())
    triangular = torch.linalg.cholesky(kernel).T.cpu().numpy()
    rhs = (lower_change.double() / (input_norms * norms)).cpu().numpy()
    moved = solve_triangular(triangular.T, rhs, lower=True, check_finite=True)
    result, _ = nnls(triangular, moved, maxiter=20 * len(rhs))
    nonnegative = torch.from_numpy(result).to(x.device)
    return ((direction * nonnegative[:, None]).T @ projected).float(), int((nonnegative > 0).sum())
