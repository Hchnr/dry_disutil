"""Deterministic Gaussian moments for bias-free SwiGLU channels.

All APIs take raw *rows* of the gate/up tensors. A pre-FFN RMSNorm gain
may be folded into those rows before calling. No generated hidden states
or corpus statistics are required by the kernel.
"""

from functools import lru_cache
import math

import numpy as np
import torch
from torch import Tensor
import torch.nn.functional as F


@lru_cache(maxsize=24)
def _quadrature(order: int, device: torch.device) -> tuple[Tensor, Tensor]:
    if order < 2:
        raise ValueError("order must be at least two")
    z, w = np.polynomial.hermite_e.hermegauss(order)
    return torch.from_numpy(z).to(device), torch.from_numpy(w / math.sqrt(2 * math.pi)).to(device)


def _dot(a: Tensor, b: Tensor) -> Tensor:
    return (a * b).sum(-1)


def _diagonal(g: Tensor, u: Tensor, z: Tensor, w: Tensor) -> Tensor:
    # E[(u'x)^2 | q'x=t] = ||u||² + (q'u)² (t² - 1), q = g/||g||.
    a = g.norm(dim=-1)
    p = _dot(u, g) / a.clamp_min(1e-100)
    f = F.silu(a[:, None] * z)
    return (
        (w * f.square() * (_dot(u, u)[:, None] + p.square()[:, None] * (z.square() - 1)))
        .sum(-1)
        .clamp_min(0)
    )


def _cross(g: Tensor, u: Tensor, h: Tensor, v: Tensor, z: Tensor, w: Tensor) -> Tensor:
    # Resolve the gate projections in a two-dimensional orthonormal basis
    # using scalar dots. With collinear gates the second basis axis drops out.
    a = g.norm(dim=-1)
    a_inv = a.clamp_min(1e-100).reciprocal()
    b = _dot(h, g) * a_inv
    hh = _dot(h, h)
    c2 = (hh - b.square()).clamp_min(0)
    regular = c2 > hh * 1e-12
    c = torch.where(regular, c2.sqrt(), 0.0)
    c_inv = torch.where(regular, c.clamp_min(1e-100).reciprocal(), 0.0)
    e = _dot(u, g) * a_inv
    p = _dot(v, g) * a_inv
    f = (_dot(u, h) - e * b) * c_inv
    q = (_dot(v, h) - p * b) * c_inv
    uv = _dot(u, v)
    y = z[:, None]
    x = z[None, :]
    # Gaussian conditioning integrates the up projections analytically.
    # Only the two scalar SiLU gates require numerical integration.
    gate1 = (w * F.silu(a[:, None] * z))[:, :, None]
    gate2 = w * F.silu(b[:, None, None] * y + c[:, None, None] * x)
    moments = (
        uv[:, None, None]
        + (e * p)[:, None, None] * (y.square() - 1)
        + (e * q + f * p)[:, None, None] * (x * y)
        + (f * q)[:, None, None] * (x.square() - 1)
    )
    return (gate1 * gate2 * moments).sum((1, 2))


def _check(*matrices: Tensor) -> None:
    if any(
        t.shape != matrices[0].shape or t.ndim != 2 or t.device != matrices[0].device for t in matrices
    ):
        raise ValueError("gate and up rows must have identical [n, d] shape and device")


def _split_rows(*matrices: Tensor, chunk: int):
    if chunk < 1:
        raise ValueError("chunk must be positive")
    for start in range(0, len(matrices[0]), chunk):
        yield [t[start : start + chunk].double() for t in matrices]


def diagonal(gate: Tensor, up: Tensor, order: int = 16, chunk: int = 4096) -> Tensor:
    """E[h_i²] for one set of channels under x ~ N(0, I)."""
    _check(gate, up)
    z, w = _quadrature(order, gate.device)
    out = torch.empty(gate.shape[0], dtype=torch.float64, device=gate.device)
    for i, (g, u) in enumerate(_split_rows(gate, up, chunk=chunk)):
        out[i * chunk : (i + 1) * chunk] = _diagonal(g, u, z, w)
    return out


def pair_moments(
    g1: Tensor, u1: Tensor, g2: Tensor, u2: Tensor, order: int = 16, chunk: int = 4096
) -> tuple[Tensor, Tensor, Tensor]:
    """Return (K11, K22, K12), each a double tensor of shape [n].

    Both directions of conditioning give the same integral analytically.
    Averaging the quadrature estimates enforces exact swap symmetry; the
    Cauchy bound avoids a negative residual on almost collinear channels.
    """
    _check(g1, u1, g2, u2)
    z, w = _quadrature(order, g1.device)
    out = torch.empty(3, len(g1), dtype=torch.float64, device=g1.device)
    for i, (g, u, h, v) in enumerate(_split_rows(g1, u1, g2, u2, chunk=chunk)):
        a = _diagonal(g, u, z, w)
        b = _diagonal(h, v, z, w)
        ab = (_cross(g, u, h, v, z, w) + _cross(h, v, g, u, z, w)) * 0.5
        bound = (a * b).sqrt()
        out[:, i * chunk : (i + 1) * chunk] = torch.stack((a, b, ab.clamp(-bound, bound)))
    return tuple(out.unbind())


def even_moments(
    g1: Tensor, u1: Tensor, g2: Tensor, u2: Tensor, chunk: int = 4096
) -> tuple[Tensor, Tensor, Tensor]:
    """Closed-form diagonal and cross moments of the even components."""
    _check(g1, u1, g2, u2)
    out = torch.empty(3, len(g1), dtype=torch.float64, device=g1.device)
    for i, (g, u, h, v) in enumerate(_split_rows(g1, u1, g2, u2, chunk=chunk)):
        gu, hv = _dot(g, u), _dot(h, v)
        a = _dot(g, g) * _dot(u, u) + 2 * gu.square()
        b = _dot(h, h) * _dot(v, v) + 2 * hv.square()
        ab = gu * hv + _dot(g, h) * _dot(u, v) + _dot(g, v) * _dot(u, h)
        out[:, i * chunk : (i + 1) * chunk] = 0.25 * torch.stack((a, b, ab))
    return tuple(out.unbind())
