"""Swap equally sized BF16 midpoint moves while protecting multiple input cohorts."""

import torch


def quota_preserving_swaps(move, selected, cohorts, *, seed, block_width=64, sweeps=2):
    """Reassign a signed move only to another coordinate with the same step.

    A cohort contains token-by-feature inputs and row-by-token residuals in
    their common scale. Each proposed pair must reduce *every* cohort loss;
    later proposals see the exact linear response of all earlier swaps.
    """
    if len(cohorts) < 2 or torch.any(selected & (move == 0)):
        raise ValueError("Need at least two cohorts and a valid starting midpoint mask")
    maker = torch.Generator(device=move.device).manual_seed(seed)
    mask = selected.clone()
    inputs, errors = zip(*cohorts, strict=True)
    residuals = [x.clone() for x in errors]
    totals = torch.stack([r.square().sum() / r.shape[1] for r in residuals]).clamp_min(1e-20)
    rows = torch.arange(move.shape[0], device=move.device)
    for _ in range(sweeps):
        order = torch.randperm(move.shape[1], generator=maker, device=move.device)
        for columns in order.split(block_width):
            d = move[:, columns]
            active = mask[:, columns]
            valid = active[:, :, None] & ~active[:, None, :] & (d[:, :, None] == d[:, None, :])
            score = torch.zeros(valid.shape, dtype=d.dtype, device=d.device)
            for x, residual, scale in zip(inputs, residuals, totals, strict=True):
                data = x[:, columns]
                gram = data.T @ data / len(data)
                norms = gram.diagonal()
                diffs = (norms[:, None] + norms[None, :] - 2 * gram).clamp_min(0.)
                grad = ((2 / len(data)) * (residual @ data)) * d
                loss = grad[:, None, :] - grad[:, :, None] + d.square()[:, :, None] * diffs
                valid &= loss < 0
                score += loss / scale
            pair = score.masked_fill_(~valid, torch.inf).flatten(1).argmin(1)
            old, new = pair // len(columns), pair % len(columns)
            keep = valid[rows, old, new]
            source, target = columns[old], columns[new]
            weight = d[rows, old] * keep
            mask[rows, source] ^= keep
            mask[rows, target] ^= keep
            for x, residual in zip(inputs, residuals, strict=True):
                residual.add_(weight[:, None] * (x[:, target] - x[:, source]).T)
    return mask
