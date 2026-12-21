from pathlib import Path
from runpy import run_path
from types import SimpleNamespace

import pytest
import torch

from drydistill.weight_moments import Gaussian, ff_metric_and_residual, quadrature, swiglu_moments


@pytest.fixture(scope="function")
def ffn_frontier(monkeypatch):
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    monkeypatch.syspath_prepend(str(scripts))
    return run_path(str(scripts / "query_layered_ffn_frontier.py"))


def test_joint_tail_risk_retains_signed_cross_terms(ffn_frontier):
    risk = ffn_frontier["risks"]
    directions = torch.tensor([[1.0, -1.0]])
    actual = risk(directions, torch.ones(2, 2), torch.eye(1))
    torch.testing.assert_close(actual, torch.tensor([0.0, 1.0, 1.0]))
    independent = risk(directions, torch.eye(2), torch.eye(1))
    torch.testing.assert_close(independent, torch.tensor([0.0, 1.0, 2.0]))


def test_budget_respects_equal_parameter_count_and_layer_cap(ffn_frontier):
    cost = torch.arange(33, dtype=torch.float32)
    assert ffn_frontier["budgets"]([cost, 2 * cost, 3 * cost], 16) == [32, 16, 0]


def test_tail_profile_matches_original_gaussian_propagation(ffn_frontier):
    generator = torch.Generator().manual_seed(1)
    gate, up, down = (torch.randn(shape, generator=generator) for shape in ((6, 3), (6, 3), (3, 6)))
    mlp = SimpleNamespace(**{name + "_proj": SimpleNamespace(weight=w) for name, w in
                            (("gate", gate), ("up", up), ("down", down))})
    norm = SimpleNamespace(weight=torch.tensor([1.0, 1.5, 2.0]), variance_epsilon=1e-6)
    block = SimpleNamespace(mlp=mlp, post_feedforward_layernorm=norm)
    x = Gaussian(torch.tensor([1.0, 0.2, -0.1]), torch.eye(3))
    nodes, weights = quadrature("cpu")
    moments = swiglu_moments(gate, up, x, nodes, weights)
    metric, expected = ff_metric_and_residual(x, x, gate, up, down, moments, None, norm)
    actual, (tail, _, _, _) = ffn_frontier["layer_profile"](x, block, nodes, weights, 4)
    torch.testing.assert_close(actual.mean, expected.mean)
    torch.testing.assert_close(actual.covariance, expected.covariance)
    torch.testing.assert_close(tail, (metric * moments.second).argsort()[:4])
