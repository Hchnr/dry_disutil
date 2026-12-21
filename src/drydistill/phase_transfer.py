"""Map phase-conditional teacher margins into an existing FFN down projection."""

import torch


def rmsnorm_vjp(inputs, gain, epsilon, cotangent):
    """Apply the transpose of the RMSNorm Jacobian on each input row."""
    mean_square = inputs.square().mean(dim=-1, keepdim=True) + epsilon
    weighted = gain * cotangent
    radial = (weighted * inputs).mean(dim=-1, keepdim=True) / mean_square
    return (weighted - radial * inputs) * mean_square.rsqrt()


def protected_solver(keys, protect, singular_floor, ridge_relative):
    """Build the dual of a ridge solve in the complement of protected keys."""
    x = keys.double()
    guard = protect.double()
    guard = guard / guard.norm(dim=1, keepdim=True).clamp_min(torch.finfo(torch.float64).eps)
    eigenvalues, eigenvectors = torch.linalg.eigh(guard @ guard.T)
    active = eigenvalues > eigenvalues[-1] * singular_floor**2
    basis = (eigenvectors[:, active].T @ guard) / eigenvalues[active].sqrt()[:, None]
    projected = x - (x @ basis.T) @ basis
    gram = projected @ projected.T
    scale = gram.diagonal().mean()
    if not torch.isfinite(scale) or scale <= 0:
        raise ValueError("No editable phase directions remain after protection")
    system = gram + torch.eye(len(x), device=x.device, dtype=x.dtype) * (ridge_relative * scale)
    operator = torch.linalg.solve(system, projected).float()
    return operator, {
        "protected_rank": int(active.sum()),
        "projected_key_energy_fraction": float(projected.square().sum() / x.square().sum()),
    }


def fold_into_bf16(weight, keys, desired, operator, correction_passes, correction_fraction):
    """Solve an additive edit and measure the residual on the native BF16 grid."""
    anchor = weight.float()
    ideal = anchor + desired.T @ operator
    energy = []
    for iteration in range(correction_passes + 1):
        rounded = ideal.to(torch.bfloat16)
        correction = desired - keys @ (rounded.float() - anchor).T
        energy.append(float(correction.square().sum()))
        if iteration < correction_passes:
            ideal += correction_fraction * (correction.T @ operator)
    return rounded, energy
