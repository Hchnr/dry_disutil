"""Joint BF16 tie resolution for the two Q and two K gains of a RoPE plane."""

import torch


def paired_rows(weight, heads):
    """Represent RoPE's split-half coordinate pairing with a per-layer RMS proxy."""
    rows = weight.shape[0]
    if weight.ndim != 2 or rows % (2 * heads):
        raise ValueError("Expected complete two-coordinate rotary planes")
    projected = weight.double()
    scale = projected.square().sum() / rows
    if not bool(torch.isfinite(scale) & (scale > 0)):
        raise ValueError("Invalid projection RMS")
    return (projected / scale.sqrt()).reshape(heads, 2, -1, weight.shape[1]).transpose(1, 2).flatten(0, 1)


def paired_gains(query, key, heads):
    if query.shape != key.shape or query.ndim != 1 or len(query) % (2 * heads):
        raise ValueError("Q and K must have the same full rotary layout")
    terms = (g.reshape(heads, 2, -1).transpose(1, 2).flatten(0, 1) for g in (query, key))
    return torch.cat(tuple(terms), dim=-1)


def unpack_gains(words, heads):
    return tuple(half.reshape(heads, -1, 2).transpose(1, 2).reshape(-1)
                 for half in words.split(2, dim=-1))


def tie_alternatives(left, right, midpoint):
    """Keep exactly the rounding sites with a second equally close BF16 value."""
    if midpoint.dtype != torch.bfloat16 or left.shape != right.shape or left.shape != midpoint.shape:
        raise ValueError("Expected shape-matched BF16 midpoint gains")
    target = (left.double() + right.double()) * .5
    expected = target.bfloat16()
    if not torch.equal(midpoint.view(torch.int16), expected.view(torch.int16)):
        raise ValueError("Checkpoint is not the actual nearest-even teacher midpoint")
    direction = torch.full_like(midpoint, float("inf"))
    direction = torch.where(target > midpoint.double(), direction, -direction)
    neighbor = torch.nextafter(midpoint, direction)
    same_error = ((neighbor.double() - target).abs() == (midpoint.double() - target).abs())
    tied = (target != midpoint.double()) & same_error & torch.isfinite(neighbor)
    return torch.where(tied, neighbor, midpoint), tied


def coefficients(words):
    q0, q1, k0, k1 = words.double().unbind(-1)
    return torch.stack((q0 * k0, q1 * k1, -(q0 * k1), q1 * k0), dim=-1)


def operator_gram(left, right):
    """Contract two sets of low-rank operator bases, with separate sine and cosine blocks."""
    left_query, left_key = left
    right_query, right_key = right
    q = left_query @ right_query.transpose(-1, -2)
    k = left_key @ right_key.transpose(-1, -2)
    q_indices = [0, 1, 0, 1]
    k_indices = [0, 1, 1, 0]
    quadrant = q.new_tensor(((1, 1, 0, 0), (1, 1, 0, 0), (0, 0, 1, 1), (0, 0, 1, 1)))
    return q[:, q_indices][:, :, q_indices] * k[:, k_indices][:, :, k_indices] * quadrant


def quadratic(left, metric, right):
    return torch.einsum("...i,...ij,...j->...", left, metric, right)


def objective(midpoint, teacher_words, midpoint_rows, teacher_rows):
    """Get the exact gain-only objective for the chosen fixed projection RMS proxy."""
    signed = coefficients(midpoint)
    code, math = map(coefficients, teacher_words)
    code_rows, math_rows = teacher_rows
    metric = operator_gram(midpoint_rows, midpoint_rows)
    response = .5 * (
        (operator_gram(midpoint_rows, code_rows) @ code[..., None]).squeeze(-1)
        + (operator_gram(midpoint_rows, math_rows) @ math[..., None]).squeeze(-1)
    )
    gradient_half = (metric @ signed[..., None]).squeeze(-1) - response
    teacher_energy = .25 * (
        quadratic(code, operator_gram(code_rows, code_rows), code)
        + 2 * quadratic(code, operator_gram(code_rows, math_rows), math)
        + quadratic(math, operator_gram(math_rows, math_rows), math)
    )
    loss = (quadratic(signed, metric, signed) - 2 * (signed * response).sum(-1) + teacher_energy)
    return metric, gradient_half, loss.clamp_min(0)


def loss_change(words, midpoint, metric, gradient_half):
    change = coefficients(words) - coefficients(midpoint)
    return quadratic(change, metric, change) + 2 * (change * gradient_half).sum(-1)


def select_ties(midpoint, alternative, metric, gradient_half):
    """Exhaust the at most 16 equidistant rounding combinations per plane."""
    options = torch.arange(16, device=midpoint.device)[:, None]
    bits = torch.arange(4, device=midpoint.device)[None]
    mask = ((options >> bits) & 1).bool()
    candidates = torch.where(mask[None], alternative[:, None], midpoint[:, None])
    changes = loss_change(candidates, midpoint[:, None], metric[:, None], gradient_half[:, None])
    selected = changes.argmin(dim=-1)
    return candidates[torch.arange(len(midpoint), device=midpoint.device), selected]
