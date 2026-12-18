"""Weight-only and calibrated reductions of bias-free SwiGLU layers.

The global residual coordinate system is unchanged. All mappings are dense
and the fitted coefficients are absorbed into the exported down projection.
"""

from dataclasses import dataclass

import torch
from torch import Tensor
import torch.nn.functional as F
import numpy as np

from .kernel import even_moments, pair_moments


@dataclass
class Edges:
    """Uncentered channel moments on a directed, sparse candidate graph."""

    src: Tensor
    dst: Tensor
    kii: Tensor
    kjj: Tensor
    kij: Tensor
    norm_down2: Tensor
    allowed: Tensor

    @property
    def coefficient(self) -> Tensor:
        return torch.where(self.allowed, self.kij / self.kjj.clamp_min(1e-100), 0.0)

    @property
    def error(self) -> Tensor:
        residual = (self.kii - self.kij * self.coefficient).clamp_min(0)
        return torch.where(self.allowed, self.norm_down2 * residual, torch.inf)


def candidates(
    gate: Tensor,
    up: Tensor,
    seed: int,
    near: int = 16,
    random: int = 16,
    rows: Tensor | None = None,
    block: int = 512,
) -> tuple[Tensor, Tensor]:
    """Return near neighbors first, then random non-neighbors without replacement."""
    if gate.shape != up.shape or gate.ndim != 2:
        raise ValueError("requires matching gate/up [m,d] tensors")
    m = len(gate)
    if m < 2 or near < 1 or random < 0 or block < 1:
        raise ValueError("invalid channel count or candidate parameters")
    k = min(near, m - 1)
    r = min(random, m - 1 - k)
    gen = torch.Generator(device=gate.device).manual_seed(seed)
    if rows is None:
        rows = torch.arange(m, device=gate.device)
    g = F.normalize(gate.float(), dim=-1)
    u = F.normalize(up.float(), dim=-1)
    ids = []
    for idx in rows.split(block):
        sim = (g[idx] @ g.T) * (u[idx] @ u.T).abs()
        sim.scatter_(1, idx[:, None], -torch.inf)
        nn = sim.topk(k, dim=1).indices
        if r:
            noise = torch.rand(sim.shape, device=gate.device, generator=gen)
            noise.scatter_(1, idx[:, None], -torch.inf)
            noise.scatter_(1, nn, -torch.inf)
            nn = torch.cat((nn, noise.topk(r, dim=1).indices), dim=1)
        ids.append(nn)
    dst = torch.cat(ids)
    return rows[:, None].expand_as(dst), dst


def score_edges(
    gate: Tensor,
    up: Tensor,
    down: Tensor,
    src: Tensor,
    dst: Tensor,
    gain: Tensor | None = None,
    *,
    even: bool = False,
    gram: Tensor | None = None,
    order: int = 16,
    chunk: int = 4096,
) -> Edges:
    """Score i -> j substitutions by a proxy, or use an empirical mean Gram.

    Scale-invariant degeneracy check: Kjj / ||u_j||² must exceed 1e-12.
    Keeping raw u,d throughout is equivalent to normalizing u and folding
    the resulting norm into d before matching, then undoing the change.
    """
    g = gate.float()
    u = up.float()
    if gain is not None:
        g = g * gain.float()
        u = u * gain.float()
    if gram is not None:
        a, b, ab = gram.diagonal()[src], gram.diagonal()[dst], gram[src, dst]
        a, b, ab = a.double(), b.double(), ab.double()
    else:
        out = torch.empty((3, src.numel()), dtype=torch.float64, device=g.device)
        for pos, (i, j) in enumerate(zip(src.flatten().split(chunk), dst.flatten().split(chunk))):
            kwargs = {} if even else {"order": order}
            fn = even_moments if even else pair_moments
            out[:, pos * chunk : (pos + 1) * chunk] = torch.stack(fn(g[i], u[i], g[j], u[j], **kwargs))
        a, b, ab = (row.reshape_as(src) for row in out)
    dn = down.float().square().sum(dim=0)[src]
    allowed = b > 1.0e-12 * up.float().square().sum(dim=1)[dst]
    return Edges(src, dst, a, b, ab, dn, allowed)


def greedy(edges: Edges, width: int, n_pairs: int) -> Tensor:
    """Return flat indices into edges, ordered by ascending substitution error."""
    if not 0 <= n_pairs <= width // 2:
        raise ValueError("one pass requires 0 <= pairs <= width/2")
    err = edges.error.flatten().cpu().numpy()
    src = edges.src.flatten().cpu().numpy()
    dst = edges.dst.flatten().cpu().numpy()
    used = np.zeros(width, dtype=bool)
    order = np.argsort(err, kind="stable")
    chosen = []
    for ix in order:
        i, j = src[ix], dst[ix]
        if used[i] or used[j] or i == j:
            continue
        if len(chosen) == n_pairs or not np.isfinite(err[ix]):
            break
        chosen.append(ix)
        used[i] = used[j] = True
    return torch.as_tensor(chosen, device=edges.src.device, dtype=torch.long)


@dataclass
class Plan:
    """Pairs are disjoint. 'keep' gives the exact output row order."""

    keep: Tensor
    src: Tensor
    dst: Tensor
    coeff: Tensor

    def export(self) -> dict:
        return {k: v.tolist() for k, v in vars(self).items()}

    def with_coeff(self, coeff: Tensor) -> "Plan":
        return Plan(self.keep, self.src, self.dst, coeff)


def selection(
    gate: Tensor,
    up: Tensor,
    down: Tensor,
    edges: Edges,
    target_width: int,
    *,
    seed: int = 17,
    gain: Tensor | None = None,
    gram: Tensor | None = None,
    order: int = 16,
) -> Plan:
    m = len(gate)
    if not (m + 1) // 2 <= target_width <= m:
        raise ValueError("compressed width must be within [ceil(width/2), width]")
    taken = torch.zeros(m, device=up.device, dtype=torch.bool)
    n = m - target_width
    parts = []
    while n:
        ix = greedy(edges, m, n)
        if not len(ix):
            # All remaining directions degenerate: explicit zero compensation.
            rest = torch.where(~taken)[0]
            i, j = rest[:n], rest[n : 2 * n]
            c = torch.zeros(n, device=gate.device, dtype=torch.float64)
        else:
            i = edges.src.flatten()[ix]
            j = edges.dst.flatten()[ix]
            c = edges.coefficient.flatten()[ix]
        parts.append((i, j, c))
        n -= len(i)
        taken[i] = taken[j] = True
        if n:
            rest = torch.where(~taken)[0]
            s, d = candidates(gate[rest], up[rest], seed + len(parts))
            edges = score_edges(gate, up, down, rest[s], rest[d], gain, gram=gram, order=order)
    if not parts:
        empty = torch.empty(0, dtype=torch.long, device=gate.device)
        return Plan(torch.arange(m, device=gate.device), empty, empty, empty.double())
    i, j, c = (torch.cat(col) for col in zip(*parts))
    mask = torch.ones_like(taken)
    mask[i] = False
    return Plan(torch.where(mask)[0], i, j, c)


def rewrite(gate: Tensor, up: Tensor, down: Tensor, plan: Plan) -> tuple[Tensor, Tensor, Tensor]:
    """Apply the plan without mutating the input weights."""
    d = down.to(torch.float32, copy=True)
    d[:, plan.dst] += d[:, plan.src] * plan.coeff.float()[None, :]
    return (
        gate[plan.keep].contiguous(),
        up[plan.keep].contiguous(),
        d[:, plan.keep].to(down.dtype).contiguous(),
    )


@torch.no_grad()
def compress(
    gate: Tensor,
    up: Tensor,
    down: Tensor,
    target_width: int,
    *,
    gain: Tensor | None = None,
    seed: int = 17,
) -> tuple[Tensor, Tensor, Tensor, dict]:
    """Weight-only single-layer mapping, including all indices for replay."""
    if gate.shape != up.shape or gate.T.shape != down.shape:
        raise ValueError("incompatible gate/up/down shapes")
    src, dst = candidates(gate, up, seed)
    edges = score_edges(gate, up, down, src, dst, gain)
    plan = selection(gate, up, down, edges, target_width, seed=seed, gain=gain)
    return *rewrite(gate, up, down, plan), plan.export()


def ridge_down(down: Tensor, gram: Tensor, keep: Tensor, regularization: float = 0.01) -> Tensor:
    """Refit down by minimizing reconstruction MSE plus a relative ridge.

    GRAIL-style output refit using the teacher uncentered activation Gram.
    A is solved by Cholesky rather than explicitly inverted.
    """
    g = gram[keep].double()
    a = g[:, keep].contiguous()
    scale = a.diagonal().mean().clamp_min(1.0e-15)
    a.diagonal().add_(scale * regularization)
    factor = torch.linalg.cholesky(a)
    out = torch.cholesky_solve(g @ down.T.double(), factor)
    return out.T.to(down.dtype).contiguous()


def lila_split(up: Tensor, rank: int = 32, iterations: int = 100, seed: int = 17) -> Tensor:
    """LILA Sensitivity + Split (arXiv:2609.11163, §3 & Table 15).

    Signed split is along features, preserving one row per FFN channel.
    Scores are row norms of the nonnegative rank-r reconstruction.
    """
    gen = torch.Generator(device=up.device).manual_seed(seed)
    x = torch.cat((up.float().relu(), (-up.float()).relu()), dim=1)
    a = torch.rand((len(x), rank), generator=gen, device=x.device)
    b = torch.rand((rank, x.shape[1]), generator=gen, device=x.device)
    for _ in range(iterations):
        b *= (a.T @ x) / ((a.T @ a) @ b).clamp_min(1.0e-12)
        a *= (x @ b.T) / ((a @ (b @ b.T))).clamp_min(1.0e-12)
    return (a @ b).norm(dim=1)


def folding(
    gate: Tensor, up: Tensor, down: Tensor, target_width: int, seed: int = 17, iterations: int = 15
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """FFN-only Model Folding adaptation (arXiv:2502.10216, §3.1, App. I).

    Joint Euclidean k-means on gate/up/down descriptions. Centroids are
    initialized with distinct channels, empty clusters are repaired by
    moving high-error examples from non-singleton clusters.
    """
    m, d = gate.shape
    if not 0 < target_width <= m:
        raise ValueError("invalid folded width")
    gen = torch.Generator(device=gate.device).manual_seed(seed)
    desc = torch.cat([gate, up, down.T], dim=1).float()
    index = torch.randperm(m, generator=gen, device=gate.device)[:target_width]
    centers = desc[index]
    prior = None
    for _ in range(iterations):
        dist = centers.square().sum(1) - 2.0 * (desc @ centers.T)
        values, labels = dist.min(1)
        counts = torch.bincount(labels, minlength=target_width)
        missing = torch.where(counts == 0)[0]
        if len(missing):
            error = values + desc.square().sum(1)
            # Preserve at least one element for every nonempty cluster.
            order = error.argsort()
            first = torch.full_like(counts, m)
            first.scatter_reduce_(0, labels[order], torch.arange(m, device=gate.device), "amin")
            extra = order[first[labels[order]] != torch.arange(m, device=gate.device)]
            labels[extra[-len(missing) :]] = missing
            counts = torch.bincount(labels, minlength=target_width)
        if prior is not None and torch.equal(labels, prior):
            break
        prior = labels
        # Use sorted segments for deterministic sums on CUDA.
        group = labels.argsort(stable=True)
        centers = torch.segment_reduce(desc[group], "mean", lengths=counts)
    g, u, out = centers.split(d, dim=1)
    return (
        g.to(gate.dtype).contiguous(),
        u.to(up.dtype).contiguous(),
        (out.T * counts).to(down.dtype).contiguous(),
        labels,
    )
