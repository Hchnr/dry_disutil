"""Fold an estimated change in the expected Value output into O weights."""

import torch


def mean_rotary(frequencies, length, window):
    """Average positive-lag rotations over all visible off-diagonal pairs."""
    span = min(length, window or length)
    if span < 2:
        raise ValueError("The closure requires at least one off-diagonal lag")
    lags = torch.arange(1, span, dtype=torch.double, device=frequencies.device)
    phase = lags[:, None] * frequencies.double()
    mass = (length - lags) / (length - lags).sum()
    return (mass @ phase.cos()).float().repeat(2), (mass @ phase.sin()).float().repeat(2)


def conditional_output(query, key, value, covariance, phase, scale, self_mass):
    """Linear coefficient of the Gaussian approximation to E[head value | query input]."""
    cosine, sine = (v[None, :, None] for v in phase)
    left, right = query.chunk(2, dim=-2)
    rotated = cosine * query + sine * torch.cat((-right, left), dim=-2)
    value_key_cov = (value @ covariance) @ key.mT
    return self_mass * value + (1 - self_mass) * scale * (value_key_cov @ rotated)


def fit_output_head(target, observed, value, output, covariance, mean, self_mass,
                    *, effective_neighbors=8, ridge=0.05):
    """Solve the per-head expected output residual regression with feature noise."""
    device, dtype = output.device, output.dtype
    width = observed.shape[-2]
    observed_center = observed @ covariance
    expected = (observed @ mean) + (1 - self_mass) * (value @ mean)
    discrepancy = target - observed
    centered = observed_center @ observed.mT
    between = discrepancy @ observed_center.mT + (discrepancy @ mean)[..., None] * expected[..., None, :]
    noise = ((1 - self_mass) ** 2 / effective_neighbors) * ((value @ covariance) @ value.mT)
    gram = centered + expected[..., None] * expected[..., None, :] + noise
    diagonal = gram.diagonal(dim1=-2, dim2=-1).mean(-1).clamp_min(1e-20)
    eye = torch.eye(width, device=device, dtype=dtype)
    system = (gram + gram.mT) / 2 + ridge * diagonal[:, None, None] * eye
    gain = torch.linalg.solve(system, between.mT).mT
    return output @ gain
