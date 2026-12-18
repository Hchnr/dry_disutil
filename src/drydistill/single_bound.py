"""Optional screening audit, kept out of M1/M2 student construction.

Under an exact Gaussian measure, let z=e'x with e=g/||g|| and p=e'u.
In the probabilists' Hermite expansion of SiLU(||g|| z), only degree 1
and even terms a_k occur. The even part of SwiGLU h is quadratic. Its
odd part of degree n is the Wick product :z^(n-1) w_n'x: where
w_n = a_(n-1) u + (n+1) p a_(n+1) e, by the Hermite recurrence.

For two channels with gate cosine r and degree-n vectors w,v, Wick's
formula gives the cross moment
(n-1)! [(w'v) r^(n-1) + (n-1) (w'e_j) (v'e_i) r^(n-2)].
After dividing by both degree-n norms, its magnitude is at most
min(1, n |r|^(n-2)). For n>=5 this is <= min(1, 5 |r|^3): when the
latter is below 1, |r|<5^(-1/3) and the bound decreases with n.
Cauchy-Schwarz on the remaining degrees therefore gives an interval
for Kij from just degrees 0 to 3 and the two one-dimensional Kii, Kjj.

Finite Gauss-Hermite integration is an approximation. The interval is
a mathematical bound for exact moments, not a guarantee for a particular
quadrature. Audit all retained and rejected edges against the frozen run.
"""

import json
import time

import numpy as np
import torch
from torch import Tensor
import torch.nn.functional as F

from .kernel import _quadrature
from .single import score_edges
from .single_probe import arguments, dump, load, projections


def intervals(g: Tensor, u: Tensor, src: Tensor, dst: Tensor, order: int):
    """Return (Kii, Kjj, lower Kij, upper Kij) for one source per row."""
    g, u = g.double(), u.double()
    a = g.norm(dim=1)
    e = g / a[:, None].clamp_min(1e-100)
    p = (u * e).sum(1)
    s = u.square().sum(1)
    z, w = _quadrature(order, g.device)
    silu = F.silu(a[:, None] * z)
    poly = torch.stack((torch.ones_like(z), (z.square() - 1) / 2, (z**4 - 6 * z.square() + 3) / 24))
    a0, a2, a4 = (silu @ (w * poly).T).unbind(1)
    diag = (w * silu.square() * (s[:, None] + p.square()[:, None] * (z.square() - 1))).sum(1)
    b1, b3 = 2 * p * a2, 4 * p * a4
    even = 0.25 * a.square() * (s + 2 * p.square())
    perpendicular = (s - p.square()).clamp_min(0)
    first = a0.square() * perpendicular + (a0 * p + b1).square()
    third = 2 * (a2.square() * perpendicular + 3 * (a2 * p + b3).square())
    tail = (diag - even - first - third).clamp_min(0)

    i, j = src[:, 0], dst

    def dot(left, right):
        return (left[i] @ right.T).gather(1, j)

    r, eu, ue, uv = dot(e, e), dot(e, u), dot(u, e), dot(u, u)

    def row(x):
        return x[i, None]

    approx = 0.25 * row(a) * a[j] * (row(p) * p[j] + r * uv + eu * ue)

    def pairing(alpha, beta):
        return (
            row(alpha) * alpha[j] * uv
            + row(beta) * alpha[j] * eu
            + row(alpha) * beta[j] * ue
            + row(beta) * beta[j] * r
        )

    approx += pairing(a0, b1)
    approx += 2 * (
        r.square() * pairing(a2, b3) + 2 * r * (row(a2) * ue + row(b3) * r) * (a2[j] * eu + b3[j] * r)
    )
    radius = (row(tail) * tail[j]).sqrt() * (5 * r.abs().pow(3)).clamp_max(1)
    return row(diag).expand_as(j), diag[j], approx - radius, approx + radius


def screen(weights, src, dst, order, guard):
    g, u, d, gain = weights
    gate, up = g.float(), u.float()
    if gain is not None:
        gate, up = gate * gain.float(), up * gain.float()
    a, b, lo, hi = intervals(gate, up, src, dst, order)
    valid = b > 1e-12 * u.float().square().sum(1)[dst]
    high = torch.maximum(lo.abs(), hi.abs())
    low = torch.maximum(lo, -hi).clamp_min(0)
    denom = b.clamp_min(1e-100)
    norm = d.float().square().sum(0)[src]
    lower = torch.where(valid, (a - high.square() / denom).clamp_min(0) * norm, torch.inf)
    upper = torch.where(valid, (a - low.square() / denom).clamp_min(0) * norm, torch.inf)
    active = lower <= upper.min(dim=1, keepdim=True).values * (1 + guard) + 1e-18
    x, y = torch.where(active)
    cost = torch.full_like(lower, torch.inf)
    cost[x, y] = score_edges(g, u, d, src[x, y], dst[x, y], gain, order=order).error
    return cost.min(1), len(x), lower, upper


@torch.inference_mode()
def run(args):
    cfg = json.loads(args.config.read_text())
    root = args.results / "qwen"
    net, _ = load("qwen", cfg, args.device)
    order, guard = cfg["order"], cfg["even_guard"]
    data = {}

    def sync():
        if torch.device(args.device).type == "cuda":
            torch.cuda.synchronize(args.device)
        return time.perf_counter()

    for layer in cfg["models"]["qwen"]["diagnostic_layers"]:
        weights = projections(net.model.layers[layer - 1], True)
        g, u, d, gain = weights
        with np.load(root / f"predictions-{layer}.npz") as f:
            src, dst = (torch.as_tensor(f[k], device=args.device) for k in ("src", "dst"))
            old = f["weight"]
        samples = {"full": [], "interval": []}
        for rep in range(args.repeats + 1):
            for method in (("full", "interval") if rep % 2 else ("interval", "full")):
                start = sync()
                if method == "full":
                    all_costs = score_edges(g, u, d, src, dst, gain, order=order).error
                    winner = all_costs.min(1)
                else:
                    picked, n, lower, upper = screen(weights, src, dst, order, guard)
                duration = sync() - start
                if rep:
                    samples[method].append(duration)
        np.testing.assert_array_equal(old, winner.indices.cpu().numpy())
        report = data[layer] = {
            "candidate_count": src.numel(),
            "integrated": n,
            "wrong_index": int((winner.indices != picked.indices).sum()),
            "wrong_error": int((picked.values > winner.values * (1 + guard) + 1e-18).sum()),
            "interval_violations": int(
                (
                    (lower > all_costs * (1 + guard) + 1e-18) | (all_costs > upper * (1 + guard) + 1e-18)
                ).sum()
            ),
            "median_ms": {k: float(np.median(v)) * 1000 for k, v in samples.items()},
            "seconds": samples,
        }
        print(layer, report)
    dump(root / "experimental-bound.json", {"order": order, "guard": guard, "layers": data})


if __name__ == "__main__":
    parser = arguments(__doc__)
    parser.add_argument("--repeats", type=int, default=7)
    run(parser.parse_args())
