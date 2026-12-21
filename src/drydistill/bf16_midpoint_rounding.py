"""Choose between equally close BF16 endpoints of merged linear weights."""

import torch


def midpoint_ties(left, right, nearest):
    """Return the FP32 midpoint and a signed move that is zero off exact ties."""
    midpoint = (left.float() + right.float()) * 0.5
    if not torch.equal(nearest, midpoint.to(torch.bfloat16)):
        raise ValueError("The starting weight must be the nearest-even BF16 midpoint")
    error = nearest.float() - midpoint
    direction = torch.where(error > 0, -torch.inf, torch.inf).to(nearest.dtype)
    alternate = torch.nextafter(nearest, direction).float()
    opposite = alternate - midpoint
    move = torch.where((error != 0) & (opposite == -error), opposite - error, 0.)
    return midpoint, move


def coordinated_flips(error, move, document_inputs, *, seed, block_width=128, sweeps=2):
    """Reduce squared linear response error independently in two document halves.

    Each output row can flip one weight per block. The cost of each such move is
    computed in both halves before choosing it, including the diagonal cost.
    Replaying the accepted move in the residual accounts for future interactions.
    """
    if len(document_inputs) != 2:
        raise ValueError("Exactly two disjoint calibration halves are required")
    generator = torch.Generator(device=error.device).manual_seed(seed)
    inputs = tuple(torch.nn.functional.normalize(x.float(), dim=-1) for x in document_inputs)
    moments = tuple(x.square().mean(0) for x in inputs)
    residuals = tuple(error @ x.T for x in inputs)
    changed = torch.zeros_like(error, dtype=torch.bool)
    rows = torch.arange(error.shape[0], device=error.device)
    for _ in range(sweeps):
        order = torch.randperm(error.shape[1], generator=generator, device=error.device)
        for columns in order.split(block_width):
            eligible = move[:, columns]
            step = torch.where(changed[:, columns], -eligible, eligible)
            changes = [
                2 * (residual @ x[:, columns] / len(x)) * step + step.square() * moment[columns]
                for residual, x, moment in zip(residuals, inputs, moments, strict=True)
            ]
            eligible = (changes[0] < 0) & (changes[1] < 0)
            choice = (changes[0] + changes[1]).masked_fill(~eligible, torch.inf).argmin(1)
            active = eligible[rows, choice]
            picked = columns[choice]
            selected = step[rows, choice] * active
            changed[rows, picked] ^= active
            for residual, x in zip(residuals, inputs, strict=True):
                residual.add_(selected[:, None] * x[:, picked].T)
    return changed


def matched_shuffle(move, flipped, *, seed, chunk=128):
    """Shuffle within each output row and signed BF16 step magnitude."""
    if move.ne(0).logical_not().logical_and(flipped).any():
        raise ValueError("Can only shuffle eligible midpoint ties")
    generator = torch.Generator(device=move.device).manual_seed(seed)
    result = torch.zeros_like(flipped)
    # frexp preserves small power-of-two steps even when FP32 exponents underflow.
    fractions, exponent = torch.frexp(move)
    if ((move != 0) & (fractions.abs() != 0.5)).any():
        raise ValueError("Neighboring real BF16 values must differ by a power of two")
    groups = torch.where(move != 0, 1 + 2 * (exponent + 149) + (move < 0).int(), 0).long()
    group_count = int(groups.max()) + 1
    width = groups.shape[1]
    places = torch.arange(width, device=move.device)
    for group, chosen, output in zip(groups.split(chunk), flipped.split(chunk),
                                     result.split(chunk), strict=True):
        count = torch.zeros((len(group), group_count), dtype=torch.int32, device=move.device)
        total = count.scatter_add_(1, group, torch.ones_like(group, dtype=torch.int32))
        selected = torch.zeros_like(total).scatter_add_(1, group, chosen.int())
        noise = torch.randint(1 << 20, group.shape, generator=generator, device=move.device)
        order = (group * (1 << 20) + noise).argsort(1)
        sorted_groups = group.gather(1, order)
        offsets = (total.cumsum(1) - total).gather(1, sorted_groups)
        output.scatter_(1, order, places - offsets < selected.gather(1, sorted_groups))
        if not torch.equal(torch.zeros_like(total).scatter_add_(1, group, output.int()), selected):
            raise ValueError("The shuffle did not match physical movements by row and signed step")
    return result
