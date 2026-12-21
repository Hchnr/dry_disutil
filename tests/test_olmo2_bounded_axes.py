from itertools import product
from pathlib import Path
from runpy import run_path

import torch


def load_script(monkeypatch):
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    monkeypatch.syspath_prepend(str(scripts))
    return run_path(str(scripts / "olmo2_bounded_axes.py"))


def test_axis_certificate_bounds_projected_score_at_every_sampled_angle(monkeypatch):
    script = load_script(monkeypatch)
    rng = torch.Generator().manual_seed(12)
    gains = torch.rand((20, 2, 2), dtype=torch.float64, generator=rng)
    old = torch.rand((20, 2, 2), generator=rng) < 0.2
    new = old | (torch.rand((20, 2, 2), generator=rng) < 0.4)
    bound = script["plane_bound"](gains, old, new)
    angles = torch.linspace(-torch.pi, torch.pi, 257, dtype=torch.float64)
    rotation = torch.stack((angles.cos(), -angles.sin(), angles.sin(), angles.cos()), dim=-1).reshape(-1, 2, 2)
    kept0, kept1 = ~old, ~new
    lost = (kept0[:, 0, :, None] & kept0[:, 1, None, :]) & ~(kept1[:, 0, :, None] & kept1[:, 1, None, :])
    difference = (gains[:, 0, :, None] * gains[:, 1, None, :] * lost)[:, None] * rotation
    assert (torch.linalg.matrix_norm(difference, ord=2).amax(-1) <= bound + 1e-12).all()


def test_covariance_tail_and_global_rank_budget(monkeypatch):
    script = load_script(monkeypatch)
    rng = torch.Generator().manual_seed(8)
    rows = torch.randn(6, 5, dtype=torch.float64, generator=rng)
    sketch = torch.randn(4, 5, dtype=torch.float64, generator=rng)
    measured = script["covariance_tails"](rows, sketch)
    expected = torch.stack([(rows.T @ rows - sketch[:i].T @ sketch[:i]).norm() for i in range(len(sketch)+1)])
    torch.testing.assert_close(measured, expected)
    costs = [[1., .7, .3], [.8, .6, .4], [.5, .45, .3]]
    ranks = script["choose_ranks"](costs, 5)
    observed = max(row[rank-1] for row, rank in zip(costs, ranks, strict=True))
    assert observed == min(max(row[r-1] for row, r in zip(costs, x, strict=True))
                           for x in product(range(1, 4), repeat=3) if sum(x) <= 5)
