"""Reachable directions after adding a normalized residual branch."""

import torch


def _sphere_ray(r, v, radius_sq, preferred):
    """Find the feasible positive ray scale that minimizes raw-branch motion."""
    a = v.square().sum()
    b = r.dot(v)
    discriminant = b.square() - a * (r.square().sum() - radius_sq)
    if a <= 0 or discriminant < -1e-10:
        return None
    delta = discriminant.clamp_min(0.).sqrt()
    roots = torch.stack(((b - delta) / a, (b + delta) / a))
    roots = roots[roots > 0]
    if not roots.numel():
        return None
    return roots[(roots - preferred).abs().argmin()]


def last_branch_target(skip, raw, post_gain, final_direction, epsilon):
    """Find the minimum raw edit reaching a final-feature ray at the same RMS.

    The final direction is expressed before the final gain, so multiplying
    by a positive scalar preserves the ideal direction after final RMSNorm.
    Return None if no positive point on this ray lies on the fixed sphere.
    """
    skip, raw, post_gain, final_direction = (
        torch.as_tensor(x, dtype=torch.float64) for x in (skip, raw, post_gain, final_direction)
    )
    if (post_gain == 0).any() or epsilon <= 0:
        raise ValueError("The fixed-radius reconstruction needs nonzero branch gain and positive epsilon")
    rms = (raw.square().mean() + epsilon).sqrt()
    current = raw / rms
    r, v = skip / post_gain, final_direction / post_gain
    a = v.square().sum()
    if a == 0:
        return None
    preferred = v.dot(r + current) / a
    scale = _sphere_ray(r, v, current.square().sum(), preferred)
    if scale is None:
        return None
    return (scale * v - r) * rms


def max_ray_blend(skip, raw, post_gain, goal, epsilon, *, steps=25):
    """Approach the donor direction from the feasible original residual ray."""
    skip, raw, post_gain, goal = (
        torch.as_tensor(x, dtype=torch.float64) for x in (skip, raw, post_gain, goal)
    )
    base = skip + post_gain * raw / (raw.square().mean() + epsilon).sqrt()
    current, desired = (torch.nn.functional.normalize(v, dim=0) for v in (base, goal))
    complete = last_branch_target(skip, raw, post_gain, desired, epsilon)
    if complete is not None:
        return 1., complete
    low, high, found = 0., 1., raw
    for _ in range(steps):
        mid = (low + high) * 0.5
        y = (1 - mid) * current + mid * desired
        proposal = last_branch_target(skip, raw, post_gain, y, epsilon)
        if proposal is None:
            high = mid
        else:
            low, found = mid, proposal
    return low, found


def last_branch_pair(skip, raw, post_gain, final_gain, readout_difference, epsilon, margin):
    """Find the smallest fixed-radius raw edit reaching a pairwise margin.

    The requested margin uses the original final RMS denominator. The true
    margin after casting and normalizing must be checked at the call site.
    """
    skip, raw, post_gain, final_gain, readout_difference = (
        torch.as_tensor(x, dtype=torch.float64) for x in (skip, raw, post_gain, final_gain, readout_difference)
    )
    rms = (raw.square().mean() + epsilon).sqrt()
    current = raw / rms
    radius = current.norm()
    final_rms = ((skip + post_gain * current).square().mean() + epsilon).sqrt()
    read = final_gain * readout_difference
    effective = post_gain * read
    largest = effective.norm()
    if largest == 0:
        return None
    direction = effective / largest
    old = current.dot(direction)
    projection = (margin * final_rms - skip.dot(read)) / largest
    if projection <= old:
        return raw
    if projection > radius:
        return None
    orthogonal = current - old * direction
    length = orthogonal.norm()
    if length <= 1e-12:
        # Any orthogonal tangent has identical distance when the old vector is parallel.
        axis = int(direction.abs().argmin())
        orthogonal = -direction[axis] * direction
        orthogonal[axis] += 1.
        length = orthogonal.norm()
        if length == 0:
            return None
    remaining = (radius.square() - projection.square()).clamp_min(0.).sqrt()
    return rms * (projection * direction + (remaining / length) * orthogonal)
