"""Choose BF16 neighbors for a causal edit while protecting actual FFN inputs."""

import torch


def round_with_guards(base, ideal, guard, anchor, *, seed, sweeps=2, block_width=128, anchor_penalty=16.):
    """Decrease both guard losses while penalizing drift at protected anchor actions.

    Each move stays between the FP32 ideal's adjacent BF16 bounds and is allowed
    only if the ideal is at least one quarter step from its nearest BF16 value.
    Updated residuals account for interactions between sequential choices.
    """
    nearest = ideal.to(torch.bfloat16)
    error = ideal - nearest.float()
    directions = torch.where(error > 0, torch.inf, -torch.inf).to(nearest.dtype)
    alternative = torch.nextafter(nearest, directions).float()
    move = alternative - nearest.float()
    move = torch.where(error.abs() >= .25 * move.abs(), move, 0.)
    before = nearest.float() - base.float()
    guard_parts = guard.float().chunk(2)
    anchor = anchor.float()
    residuals = [before @ x.T for x in guard_parts]
    anchor_residual = torch.zeros((before.shape[0], len(anchor)), device=before.device, dtype=before.dtype)
    moments = [x.square().mean(0) for x in guard_parts]
    anchor_moment = anchor.square().mean(0)
    scales = [r.square().sum() / r.shape[1] for r in residuals]
    target_scale = (before @ anchor.T).square().sum() / len(anchor)
    scales = [x.clamp_min(1e-20) for x in (*scales, target_scale)]
    generator = torch.Generator(device=before.device).manual_seed(seed)
    flipped = torch.zeros_like(before, dtype=torch.bool)
    rows = torch.arange(len(base), device=base.device)
    for _ in range(sweeps):
        columns = torch.randperm(before.shape[1], generator=generator, device=base.device)
        for block in columns.split(block_width):
            step = torch.where(flipped[:, block], -move[:, block], move[:, block])
            squared = step.square()
            terms = [
                (2. / len(x)) * (r @ x[:, block]) * step + squared * m[block]
                for x, r, m in zip(guard_parts, residuals, moments, strict=True)
            ]
            penalty = (2. / len(anchor)) * (anchor_residual @ anchor[:, block]) * step + squared * anchor_moment[block]
            cost = terms[0] / scales[0] + terms[1] / scales[1] + anchor_penalty * penalty / scales[2]
            useful = (terms[0] < 0) & (terms[1] < 0) & (cost < 0)
            column = cost.masked_fill(~useful, torch.inf).argmin(1)
            accept = useful[rows, column]
            chosen = block[column]
            delta = step[rows, column] * accept
            flipped[rows, chosen] ^= accept
            for x, r in zip(guard_parts, residuals, strict=True):
                r.add_(delta[:, None] * x[:, chosen].T)
            anchor_residual.add_(delta[:, None] * anchor[:, chosen].T)
    candidate = (nearest.float() + flipped * move).to(torch.bfloat16)
    return candidate, int(flipped.sum())
