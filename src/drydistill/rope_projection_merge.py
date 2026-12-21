"""Construct the leading complex factor of a two-teacher RoPE score kernel."""

import torch


def rank_one_average(code, math, midpoint):
    """Find the Frobenius-optimal rank-one average without forming either outer product."""
    q_columns = torch.stack((code[0], math[0]), dim=-1)
    k_columns = torch.stack((code[1], math[1]), dim=-1)
    q_span, q_triangular = torch.linalg.qr(q_columns, mode="reduced")
    k_span, k_triangular = torch.linalg.qr(k_columns, mode="reduced")
    q_small, singular, k_small_h = torch.linalg.svd(.5 * (q_triangular @ k_triangular.mH))
    singular_root = singular[:, :1].sqrt()
    q = (q_span @ q_small[:, :, :1]).squeeze(-1) * singular_root
    k = (k_span @ k_small_h.mH[:, :, :1]).squeeze(-1) * singular_root

    norm_floor = 1e-24
    q_mid, k_mid = midpoint
    q_factor = (q_mid.norm(dim=-1).clamp_min(norm_floor) / q.norm(dim=-1).clamp_min(norm_floor))
    k_factor = (k_mid.norm(dim=-1).clamp_min(norm_floor) / k.norm(dim=-1).clamp_min(norm_floor))
    balance = (q_factor / k_factor).sqrt()[:, None]
    q = q * balance
    k = k / balance
    reference = (q.conj() * q_mid).sum(-1) + (k.conj() * k_mid).sum(-1)
    phase = torch.polar(torch.ones_like(reference.real), reference.angle())[:, None]
    return (q * phase, k * phase), singular[:, 1].square()


def rounded_with_row_norm(factor, parent_weight, parent_gain, parent_scale):
    """Factor an effective score row back into a BF16 projection and RMS gain."""
    direction = torch.stack((factor.real, factor.imag), dim=1)
    old_norm = parent_weight.double().norm(dim=-1)
    new_norm = direction.norm(dim=-1)
    valid = (old_norm > 0) & (new_norm > 0) & parent_gain.ne(0)
    sign = parent_gain.double().sign()
    ratio = old_norm / new_norm.clamp_min(1e-24)
    raw = (direction * (sign * ratio)[..., None]).bfloat16()
    gain = (new_norm * parent_scale.squeeze() * sign / old_norm.clamp_min(1e-24)).bfloat16()
    raw = torch.where(valid[..., None], raw, parent_weight)
    gain = torch.where(valid, gain, parent_gain)
    return raw, gain, valid.all(-1)


def physical_row_change(candidate, parent):
    before = parent.double()
    return (candidate.double() - before).norm(dim=-1) / before.norm(dim=-1).clamp_min(1e-24)
