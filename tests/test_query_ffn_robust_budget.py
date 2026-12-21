from pathlib import Path
from runpy import run_path

import pytest
import torch
from torch import nn


@pytest.fixture()
def robust(monkeypatch):
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    monkeypatch.syspath_prepend(str(scripts))
    return run_path(str(scripts / "query_ffn_robust_budget.py"))


def test_integer_budget_uses_one_off_tile_layer(robust):
    grid = [0, 1, 2, 3, 4]
    costs = torch.tensor([[0, 10, 1, 20, 50], [0, 10, 1, 20, 50], [0, 2, 20, 50, 75]])
    assert robust["exact_widths"](costs, grid, 5, 2, 1) == [2, 2, 1]


def test_finite_cut_cost_matches_direct_fp32_slicing(robust):
    torch.manual_seed(1)
    down = nn.Linear(8, 6, bias=False)
    norm = nn.RMSNorm(6, eps=1e-6)
    features = torch.randn(1, 8, 8)
    tail = torch.tensor([3, 7, 1])
    grid, groups = [0, 1, 3], [1, 4, 8]
    with torch.inference_mode():
        observed = robust["cut_curve"](features, down, norm, tail, grid, groups)
        truth = norm(down(features))[0]
        expected = []
        for count in grid:
            remain = torch.ones(8, dtype=torch.bool)
            remain[tail[:count]] = False
            changed = norm(features[0, :, remain] @ down.weight[:, remain].T)
            errs = [(truth[a:b] - changed[a:b]).square().sum() / truth[a:b].square().sum()
                    for a, b in ((1, 4), (4, 8))]
            expected.append(torch.stack(errs))
    torch.testing.assert_close(observed, torch.stack(expected).double(), atol=1e-7, rtol=1e-5)
