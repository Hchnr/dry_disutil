"""Restrict a fixed-RMS pair edit to a shared subset of the FFN output rows."""

from torch.nn import functional as F


def shared_rows(raw, post_gain, final_gain, readout_pairs, width):
    effective = readout_pairs.double() * post_gain.double() * final_gain.double()
    radial = F.normalize(raw.double(), dim=-1)
    tangent = effective - (effective * radial).sum(-1, keepdim=True) * radial
    leverage = F.normalize(tangent, dim=-1).square().sum(0)
    return leverage.argsort(descending=True)[:width].sort().values


def last_pair_on_rows(skip, raw, gain, final_gain, pair, epsilon, margin, rows):
    """Move only the selected raw output axes while retaining full branch RMS."""
    skip, raw, gain, final_gain, pair = (x.double() for x in (skip, raw, gain, final_gain, pair))
    rms = (raw.square().mean() + epsilon).sqrt()
    y = raw / rms
    reference = skip + gain * y
    global_rms = (reference.square().mean() + epsilon).sqrt()
    read = final_gain * pair
    direction = (read * gain)[rows]
    length = direction.norm()
    if length == 0:
        return None
    normal = direction / length
    local = y[rows]
    radius = local.norm()
    old = local.dot(normal)
    gap = margin * global_rms - reference.dot(read)
    preferred = old + gap / length
    if gap <= 0:
        return raw
    if preferred > radius:
        return None
    tangent = local - old * normal
    if tangent.norm() <= 1e-12:
        axis = int(normal.abs().argmin())
        tangent = -normal[axis] * normal
        tangent[axis] += 1.
    if tangent.norm() == 0:
        return None
    target = raw.clone()
    target[rows] = rms * (normal * preferred + (radius.square() - preferred.square()).clamp_min(0.).sqrt()
                          * F.normalize(tangent, dim=0))
    return target
