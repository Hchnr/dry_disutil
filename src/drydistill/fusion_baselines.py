"""Two-expert, no-tuning baselines. All methods use deltas from a shared base.

TSV uses the thin SVD followed by nearest-orthonormal polar factors. ACTMat
uses uncentered delta Gram matrices, including for wide FFN layers (no width
cutoff). Both average token embeddings, LM heads and non-matrix parameters.
TIES trims globally, over all tensors of each delta, with deterministic ties.
"""

from dataclasses import dataclass
from collections.abc import Callable, Iterator

import torch
from torch import Tensor

# A chunk is large enough for efficient transfers but bounded for 100k vocabularies.
CHUNK = 4_194_304


@dataclass
class Trim:
    threshold: float
    # Number of tied entries to include, consumed in canonical checkpoint order.
    ties: int
    selected: int = 0

    def mask(self, x: Tensor) -> Tensor:
        mag = x.abs()
        mask = mag > self.threshold
        if self.ties:
            eq = mag == self.threshold
            n = int(eq.sum())
            if n > self.ties:
                eq &= (eq.flatten().cumsum(dim=0, dtype=torch.int32) <= self.ties).view_as(eq)
            mask |= eq
            self.ties -= min(n, self.ties)
        self.selected += int(mask.sum())
        return mask


def trim_plan(chunks: Callable[[], Iterator[Tensor]], keep: float = 0.2) -> Trim:
    """Exact global kth value in two streaming passes without materializing a vector.

    Inputs to this function are sequences of FP32 task differences. For
    nonnegative finite floats, lexicographic ordering of bits matches value
    ordering. Count upper 16 bits then refine the single selected bucket.
    """
    if not 0 < keep <= 1:
        raise ValueError("keep must be in (0, 1]")
    high = None
    rank = None
    for shift in (16, 0):
        counts = None
        for d in chunks():
            if d.dtype != torch.float32:
                raise TypeError("TIES trim_plan expects FP32 differences")
            x = d.contiguous().view(-1).abs().view(torch.int32)
            if shift:
                bins = x >> shift
            else:
                bins = x[(x >> 16) == high] & 65535
            if counts is None:
                counts = torch.zeros(65536, device=x.device, dtype=torch.int64)
            # Keep chunk histograms independent from the full parameter count.
            counts.add_(torch.bincount(bins, minlength=65536))
        if counts is None or int(counts.sum()) == 0:
            raise ValueError("empty or inconsistent TIES data")
        if shift and counts[0x7F80:].sum().item() > 0:
            raise ValueError("non-finite task deltas")
        if rank is None:
            rank = max(1, int(int(counts.sum()) * keep))
        sums = counts.flip(0).cumsum(0)
        bucket = int(torch.searchsorted(sums, rank))
        rank -= int(sums[bucket - 1]) if bucket else 0
        if shift:
            high = 65535 - bucket
    bits = (high << 16) | (65535 - bucket)
    return Trim(torch.tensor(bits, dtype=torch.int32).view(torch.float32).item(), rank)


def ties_delta(a: Tensor, b: Tensor, trim: tuple[Trim, Trim]) -> Tensor:
    """Elect the aggregate direction and mean only its non-zero contributors."""
    x = a * trim[0].mask(a)
    y = b * trim[1].mask(b)
    sign = (x + y).sign()
    pos_x = (x * sign) > 0
    pos_y = (y * sign) > 0
    return (x * pos_x + y * pos_y) / (1.0 + (pos_x & pos_y).float())


def _polar(x: Tensor) -> Tensor:
    """Closest matrix with orthonormal columns, via small symmetric eigendecomposition."""
    vals, vecs = torch.linalg.eigh(x.T @ x)
    if vals[0] <= vals[-1] * 1e-12:
        u, _, vt = torch.linalg.svd(x, full_matrices=False)
        return u @ vt
    return ((x @ vecs) * vals.rsqrt()) @ vecs.T


def _thin_svd(x: Tensor, rank: int) -> tuple[Tensor, Tensor, Tensor]:
    """Top singular triplets using a float64 small Gram decomposition."""
    if x.shape[0] < x.shape[1]:
        v, s, u = _thin_svd(x.T, rank)
        return u, s, v
    vals, vecs = torch.linalg.eigh(x.T @ x)
    s = vals[-rank:].flip(0).clamp_min(0).sqrt()
    if s[-1] <= s[0] * 1e-6:
        u, s, vt = torch.linalg.svd(x, full_matrices=False)
        return u[:, :rank], s[:rank], vt[:rank].T
    v = vecs[:, -rank:].flip(1)
    return (x @ v) / s, s, v


def tsv_delta(a: Tensor, b: Tensor) -> Tensor:
    """Return TSV-Merge's update, with floor(min(shape)/2) directions per expert."""
    rank = min(a.shape) // 2
    if rank < 1:
        return (a + b) * 0.5
    u1, s1, v1 = _thin_svd(a.double(), rank)
    u2, s2, v2 = _thin_svd(b.double(), rank)
    u = _polar(torch.cat((u1, u2), dim=1))
    v = _polar(torch.cat((v1, v2), dim=1))
    return ((u * torch.cat((s1, s2))) @ v.T).to(a.dtype)


def actmat_delta(a: Tensor, b: Tensor) -> Tensor:
    """Apply (da Ca + db Cb) (Ca + Cb)^+, using the FP32 pinv rank cutoff.

    The solve is done on deltas so the base is retained on the null space.
    """
    da, db = a.double(), b.double()
    gram = da.T @ da
    rhs = da @ gram
    cb = db.T @ db
    rhs.addmm_(db, cb)
    gram.add_(cb)
    del cb
    val, vec = torch.linalg.eigh(gram)
    threshold = val[-1] * len(val) * torch.finfo(a.dtype).eps
    inv = torch.where(val > threshold, val.reciprocal(), 0.0)
    return (((rhs @ vec) * inv) @ vec.T).to(a.dtype)


def merge_tensor(
    kind: str,
    key: str,
    a: Tensor,
    b: Tensor,
    base: Tensor | None = None,
    trim: tuple[Trim, Trim] | None = None,
) -> Tensor:
    """Apply one whole-model method. Return the original dtype for export."""
    if a.shape != b.shape or (base is not None and a.shape != base.shape):
        raise ValueError(f"shape mismatch for {key}")
    if kind not in {"mean", "task", "ties", "tsv", "actmat"}:
        raise ValueError(kind)
    if kind in {"actmat", "tsv"}:
        if a.ndim != 2 or key.endswith(("embed_tokens.weight", "lm_head.weight")):
            kind = "mean"
        else:
            w0 = base.float()
            fn = actmat_delta if kind == "actmat" else tsv_delta
            delta = fn(a.float() - w0, b.float() - w0)
            return (w0 + delta).to(a.dtype)
    out = torch.empty_like(a, memory_format=torch.contiguous_format)
    for start in range(0, a.numel(), CHUNK):
        s = slice(start, start + CHUNK)
        x, y = a.flatten()[s].float(), b.flatten()[s].float()
        if kind == "mean":
            z = (x + y) * 0.5
        else:
            w0 = base.flatten()[s].float()
            if kind == "task":
                z = w0 + ((x - w0) + (y - w0))
            else:
                z = w0 + ties_delta(x - w0, y - w0, trim)
        out.view(-1)[s].copy_(z)
    return out
