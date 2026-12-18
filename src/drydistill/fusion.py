"""Pure tensor operations for two-teacher, fixed-width SwiGLU fusion.

The reference is the average of *pre-normalization* FFN outputs on a shared
input. Norms, attention and embeddings are handled separately by the exporter.
"""

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
import torch
from torch import Tensor

from .kernel import pair_moments


class FFN(NamedTuple):
    gate: Tensor  # [m, d]
    up: Tensor  # [m, d]
    down: Tensor  # [d, m]

    def check(self):
        if self.gate.ndim != 2 or self.gate.shape != self.up.shape or self.down.T.shape != self.gate.shape:
            raise ValueError("expected gate/up [width, hidden] and down [hidden, width]")
        if any(x.device != self.gate.device or x.dtype != self.gate.dtype for x in self):
            raise ValueError("FFN tensors must have the same device and dtype")


@dataclass
class PairScores:
    """Local MSE for dropping, folding or keeping a pair is (zero, one, 0)."""

    zero: Tensor
    one: Tensor
    keep_a: Tensor
    coefficient: Tensor
    corr: Tensor


def _check_pair(a: FFN, b: FFN):
    a.check()
    b.check()
    if a.gate.shape != b.gate.shape or a.gate.device != b.gate.device or a.gate.dtype != b.gate.dtype:
        raise ValueError("experts must have matching shape, dtype and device")


def align_by_weight(a: FFN, b: FFN, block: int = 512) -> tuple[FFN, Tensor]:
    """Optional control for non-corresponding channel indices.

    Sort candidate pairs by cos(gate)*|cos(up)|. In each pass, assign the
    highest scoring nonconflicting proposals and repeat on the unmatched
    rows. Apply the same permutation to both rows and down-projection columns.
    """
    _check_pair(a, b)
    if block < 1:
        raise ValueError("alignment block size must be positive")
    ga, ua, gb, ub = [torch.nn.functional.normalize(x.float(), dim=1) for x in (a.gate, a.up, b.gate, b.up)]
    left = torch.arange(len(ga), device=ga.device)
    right = left.clone()
    order = torch.empty_like(left)
    while len(left):
        values, matches = [], []
        cols_g, cols_u = gb[right].T, ub[right].T
        for rows in left.split(block):
            score = (ga[rows] @ cols_g) * (ua[rows] @ cols_u).abs()
            v, j = score.max(1)
            values.append(v)
            matches.append(j)
        prefs = torch.cat(values).argsort(descending=True, stable=True)
        targets = torch.cat(matches)
        # For each proposed target, choose the earliest proposal in sorted order.
        first = torch.full_like(left, len(left))
        first.scatter_reduce_(0, targets[prefs], torch.arange(len(left), device=left.device), reduce="amin")
        used_r = first < len(left)
        winner = prefs[first[used_r]]
        order[left[winner]] = right[used_r]
        used_l = torch.zeros_like(left, dtype=torch.bool)
        used_l[winner] = True
        left, right = left[~used_l], right[~used_r]
    return FFN(b.gate[order], b.up[order], b.down[:, order].contiguous()), order


def score_pairs(a: FFN, b: FFN, order: int = 16, eps: float = 1e-12) -> PairScores:
    """Score aligned pairs without constructing a double-width network.

    For an A channel representing B, the optimal coefficient is Kab / Kaa.
    The threshold is applied in coordinates with a unit-norm up vector, so
    reciprocal rescaling of up/down cannot change the degeneracy decision.
    """
    _check_pair(a, b)
    if eps < 0:
        raise ValueError("eps must be nonnegative")
    aa, bb, ab = pair_moments(a.gate, a.up, b.gate, b.up, order=order)
    au = a.up.norm(dim=1, dtype=torch.float64).square()
    bu = b.up.norm(dim=1, dtype=torch.float64).square()
    ad = a.down.norm(dim=0, dtype=torch.float64).square() * 0.25
    bd = b.down.norm(dim=0, dtype=torch.float64).square() * 0.25
    dot = (a.down.double() * b.down.double()).sum(0) * 0.25
    valid_a, valid_b = aa > eps * au, bb > eps * bu
    ca = torch.where(valid_a, ab / aa.clamp_min(1e-100), 0.0)
    cb = torch.where(valid_b, ab / bb.clamp_min(1e-100), 0.0)
    # Leaving both coefficients zero is a well-defined fallback for two dead gates.
    keep_a_cost = (bb - ca * ab).clamp_min(0) * bd
    keep_b_cost = (aa - cb * ab).clamp_min(0) * ad
    prefer_a = ((keep_a_cost <= keep_b_cost) & valid_a) | ~valid_b
    zero = (aa * ad + bb * bd + 2 * ab * dot).clamp_min(0)
    one = torch.where(prefer_a, keep_a_cost, keep_b_cost)
    coeff = torch.where(prefer_a, ca, cb)
    corr = ab / (aa * bb).sqrt().clamp_min(1e-100)
    if not torch.isfinite(torch.stack((zero, one, coeff, corr))).all():
        raise ValueError("nonfinite pairing score")
    return PairScores(zero, one, prefer_a, coeff, corr)


def allocate(scores: PairScores, width: int | None = None, *, random_seed: int | None = None) -> Tensor:
    """Allocate 0, 1 or 2 slots to each pair, keeping exactly width slots.

    M3 first drops m-width pairs in ascending order of incremental drop cost.
    Then spend one slot on a hard pair for each dropped easy pair. Two sorted
    lists suffice: if both best choices refer to the same pair, try the next
    entry of either list. No O(m²) score matrix is needed. In the control,
    randomize the final counts while preserving the number of each slot type.
    """
    m = scores.one.numel()
    width = m if width is None else width
    if not 0 < width <= m:
        raise ValueError(f"target must be within 1..{m}")
    benefit = scores.one.cpu().numpy()
    cost = (scores.zero - scores.one).cpu().numpy()
    pay = np.argsort(cost, kind="stable")
    restore = np.argsort(-benefit, kind="stable")
    slots = np.ones(m, dtype=np.int8)
    slots[pay[: m - width]] = 0

    def next_unassigned(order, start):
        while start < m and slots[order[start]] != 1:
            start += 1
        return start

    left, right = m - width, 0
    while True:
        left = next_unassigned(pay, left)
        right = next_unassigned(restore, right)
        if left == m or right == m:
            break
        j, i = pay[left], restore[right]
        if i == j:
            x = next_unassigned(pay, left + 1)
            y = next_unassigned(restore, right + 1)
            if x == m or y == m:
                break
            if benefit[i] - cost[pay[x]] >= benefit[restore[y]] - cost[j]:
                j = pay[x]
            else:
                i = restore[y]
        if benefit[i] <= cost[j]:
            break
        slots[i], slots[j] = 2, 0
    if random_seed is not None:
        np.random.default_rng(random_seed).shuffle(slots)
    return torch.from_numpy(slots).to(scores.one.device)


def materialize(a: FFN, b: FFN, scores: PairScores, slots: Tensor) -> FFN:
    """Keep single representatives first, then the two members of double slots."""
    _check_pair(a, b)
    if (
        slots.shape != scores.one.shape
        or slots.numel() != a.gate.shape[0]
        or not ((slots == 0) | (slots == 1) | (slots == 2)).all()
        or not slots.any()
    ):
        raise ValueError("invalid assignment")
    one = torch.where(slots == 1)[0]
    two = torch.where(slots == 2)[0]
    first = scores.keep_a[one, None]

    def select(k: int) -> Tensor:
        x, y = a[k], b[k]
        if k == 2:
            x, y = x.T, y.T
        primary = torch.where(first, x[one], y[one])
        if k == 2:
            secondary = torch.where(first, y[one], x[one])
            # Avoid prematurely rounding the compensation coefficient to BF16.
            primary = primary.double() + scores.coefficient[one, None] * secondary.double()
            v = torch.cat((primary * 0.5, x[two] * 0.5, y[two] * 0.5))
            return v.T.to(x.dtype).contiguous()
        return torch.cat((primary, x[two], y[two]))

    return FFN(*(select(k) for k in range(3)))


def double_width(a: FFN, b: FFN) -> FFN:
    _check_pair(a, b)
    return FFN(torch.cat((a.gate, b.gate)), torch.cat((a.up, b.up)), torch.cat((a.down, b.down), dim=1) * 0.5)


def plan_summary(scores: PairScores, slots: Tensor) -> dict:
    proxy = torch.where(slots == 1, scores.one, torch.where(slots == 0, scores.zero, 0.0))
    n = int(slots.numel())
    return {
        "groups": n,
        "width": int(slots.sum()),
        "dropped": int((slots == 0).sum()),
        "doubled": int((slots == 2).sum()),
        "single_math": int(((slots == 1) & scores.keep_a).sum()),
        "single_code": int(((slots == 1) & ~scores.keep_a).sum()),
        "pair_correlation_median": scores.corr.median().item(),
        "zero_slot_cost_sum": scores.zero.sum().item(),
        "one_slot_cost_sum": scores.one.sum().item(),
        "assigned_cost_sum": proxy.sum().item(),
    }
