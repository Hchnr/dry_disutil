"""Polish BF16 weights using native rounding intervals on guarded responses."""

import torch


def cell_borders(base_weights, guards):
    """Represent each native BF16 guard output as a continuous response interval."""
    native = torch.nn.functional.linear(guards, base_weights)
    previous = torch.nextafter(native, torch.full_like(native, -torch.inf)).float()
    following = torch.nextafter(native, torch.full_like(native, torch.inf)).float()
    modeled = guards.float() @ base_weights.float().T
    lower = (((previous + native.float()) * .5) - modeled).clamp_max(0.)
    upper = (((following + native.float()) * .5) - modeled).clamp_min(0.)
    return lower.T.contiguous(), upper.T.contiguous()


def polish_guard_cells(base, ideal, inputs, anchors, *, seed, sweeps=8, block_width=128, warm=None):
    nearest = ideal.to(torch.bfloat16)
    bf_error = ideal - nearest.float()
    direction = torch.where(bf_error > 0, torch.inf, -torch.inf).to(nearest.dtype)
    alternative = torch.nextafter(nearest, direction).float()
    step = alternative - nearest.float()
    step = torch.where(bf_error.abs() >= .0625 * step.abs(), step, 0.)
    start = nearest if warm is None else warm
    take = start != nearest
    if not torch.equal(start.float() - nearest.float(), torch.where(take, step, 0.)):
        raise ValueError("Starting physical weights are outside the nearest two BF16 bounds")
    edit = start.float() - base.float()
    terms = []
    for native in inputs.chunk(2):
        x = native.float()
        lower, upper = cell_borders(base, native)
        current = edit @ x.T
        err = current - current.clamp(min=lower, max=upper)
        scale = (err.square().sum() / len(x)).clamp_min(1e-20)
        terms.append((x, lower, upper, current, x.square().mean(0), scale))
    anchors = anchors.float()
    anchor_moment = anchors.square().mean(0)
    anchor_error = torch.zeros((len(base), len(anchors)), dtype=edit.dtype, device=edit.device)
    anchor_scale = ((edit @ anchors.T).square().sum() / len(anchors)).clamp_min(1e-20)
    generator = torch.Generator(device=edit.device).manual_seed(seed)
    rows = torch.arange(len(base), device=base.device)
    for _ in range(sweeps):
        order = torch.randperm(edit.shape[1], generator=generator, device=edit.device)
        for block in order.split(block_width):
            motion = torch.where(take[:, block], -step[:, block], step[:, block])
            square = motion.square()
            changes = []
            for x, lo, hi, residual, moment, scale in terms:
                miss = residual - residual.clamp(min=lo, max=hi)
                bound = (2. / len(x)) * (miss @ x[:, block]) * motion + square * moment[block]
                changes.append(bound / scale)
            anchor_loss = (2. / len(anchors)) * (anchor_error @ anchors[:, block]) * motion + square * anchor_moment[block]
            objective = changes[0] + changes[1] + 16 * anchor_loss / anchor_scale
            useful = (changes[0] < 0) & (changes[1] < 0) & (objective < 0)
            proposal = objective.masked_fill(~useful, torch.inf).argmin(1)
            chosen = block[proposal]
            safe = useful[rows, proposal]
            deviation = motion[rows, proposal] * safe
            take[rows, chosen] ^= safe
            for x, _, _, residual, _, _ in terms:
                residual.add_(deviation[:, None] * x[:, chosen].T)
            anchor_error.add_(deviation[:, None] * anchors[:, chosen].T)
    return (nearest.float() + take * step).to(torch.bfloat16), int(take.sum())
