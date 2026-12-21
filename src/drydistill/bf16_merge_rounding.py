"""Resolve exact BF16 ties subject to a protected weight-space direction."""

import torch


def _minimum_residual_flips(anchor_dot, steps, eligible):
    """Take the nearest prefix of descending, direction-correcting steps."""
    improving = eligible & (steps * anchor_dot < 0)
    capacity = torch.where(improving, steps.abs(), 0).double()
    ordered, order = capacity.sort(dim=1, descending=True, stable=True)
    prefix = torch.nn.functional.pad(ordered.cumsum(dim=1), (1, 0))
    take = (anchor_dot.abs() - prefix).abs().argmin(dim=1, keepdim=True)
    rank = torch.arange(steps.shape[1], device=steps.device)
    return torch.zeros_like(eligible).scatter_(1, order, rank < take)


def _matched_flips(flip, eligible, even_move, other_move, generator):
    """Randomly reassign each row's flips within identical displacement bins."""
    even_bits = even_move.abs().contiguous().view(torch.int32).long()
    other_bits = other_move.abs().contiguous().view(torch.int32).long()
    key = torch.where(eligible, (even_bits << 32) | other_bits, -1)

    random_order = torch.rand(key.shape, device=key.device, generator=generator).argsort(dim=1)
    group_order = key.gather(1, random_order).argsort(dim=1, stable=True)
    order = random_order.gather(1, group_order)
    keys = key.gather(1, order)
    selected = flip.gather(1, order)

    edge = keys[:, :-1] != keys[:, 1:]
    columns = torch.arange(keys.shape[1], device=keys.device)
    start = torch.nn.functional.pad(edge, (1, 0), value=True)
    end = torch.nn.functional.pad(edge, (0, 1), value=True)
    left = torch.where(start, columns, 0).cummax(dim=1).values
    right = torch.where(end, columns + 1, keys.shape[1]).flip((1,))
    right = right.cummin(dim=1).values.flip((1,))
    count = torch.nn.functional.pad(selected.cumsum(dim=1), (1, 0))
    count = count.gather(1, right) - count.gather(1, left)
    return torch.zeros_like(flip).scatter_(1, order, columns - left < count)


def resolve_half_ties(anchor, target, direction, reliable, generator):
    """Return nearest-even and two equal-cost exact-midpoint choices for row axes."""
    even = target.to(torch.bfloat16)
    even_float = even.float()
    towards = torch.where(target > even_float, float("inf"), -float("inf")).to(torch.bfloat16)
    other = torch.nextafter(even, towards)
    other_float = other.float()
    step = other_float - even_float
    eligible = (
        reliable
        & (direction != 0)
        & (target != even_float)
        & (target - even_float == other_float - target)
    )
    even_move = even_float - anchor
    other_move = other_float - anchor
    signed_dot = (direction * even_move).sum(dim=1, keepdim=True, dtype=torch.float64)
    chosen = _minimum_residual_flips(signed_dot, step * direction, eligible)
    matched = _matched_flips(chosen, eligible, even_move, other_move, generator)
    return (
        even,
        torch.where(chosen, other, even),
        torch.where(matched, other, even),
        eligible,
        chosen,
        matched,
    )
