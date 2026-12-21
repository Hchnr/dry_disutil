"""Fit pairwise FFN constraints in the product of readout and input spaces."""

import torch
from torch.nn import functional as F


def local_pair_gradient(raw, skip, post_gain, final_gain, pair, post_epsilon, final_epsilon):
    """Differentiate the difference between two logits through the final two RMS norms."""
    raw, skip, post_gain, final_gain, pair = (t.double() for t in (raw, skip, post_gain, final_gain, pair))
    post_rms = (raw.square().mean(dim=-1, keepdim=True) + post_epsilon).sqrt()
    residual = skip + post_gain * raw / post_rms
    final_rms = (residual.square().mean(dim=-1, keepdim=True) + final_epsilon).sqrt()
    read = pair * final_gain
    value = (read * residual).sum(dim=-1, keepdim=True) / final_rms
    derivative = (read - residual * value / (residual.size(-1) * final_rms)) / final_rms
    post = derivative * post_gain
    radial = (post * raw).sum(dim=-1, keepdim=True) / (raw.size(-1) * post_rms.square())
    return (post - raw * radial) / post_rms


def projected_grams(features, broad, ridge):
    """Return normalized calibration inputs and their broad-guard residual directions."""
    g = F.normalize(broad.double(), dim=-1)
    norms = features.double().norm(dim=-1).clamp_min(1e-12)
    x = features.double() / norms[:, None]
    gram = g @ g.T
    gram.diagonal().add_(ridge * gram.diagonal().mean())
    projected = x - torch.linalg.solve(gram, g @ x.T).T @ g
    return x, projected, norms


def projected_pair_update(x, projected, input_norms, readout_gradient, gap_change, ridge):
    """Solve the minimum-energy separable constraints with a Hadamard Gram matrix."""
    direction = readout_gradient.double()
    norms = direction.norm(dim=-1).clamp_min(1e-12)
    direction = direction / norms[:, None]
    input_gram = x @ projected.T
    kernel = (input_gram + input_gram.T) * .5 * (direction @ direction.T)
    kernel.diagonal().add_(ridge * kernel.diagonal().mean())
    weights = torch.linalg.solve(kernel, gap_change.double() / (input_norms * norms))
    return ((direction * weights[:, None]).T @ projected).float()
