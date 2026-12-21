from pathlib import Path
from runpy import run_path

import pytest
import torch


@pytest.fixture()
def stein(monkeypatch):
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    monkeypatch.syspath_prepend(str(scripts))
    return run_path(str(scripts / "query_stein_softmax.py"))


def test_finite_softmax_preserves_both_fixed_token_masses(stein):
    numerator = torch.tensor([[1.0, 4.0, 2.0, 3.0]])
    logit = numerator.log()
    zero = torch.zeros(8, 1, 2)
    derivative, fixed = stein["finite_weights"](logit[:, :2], zero[0], logit[:, 2:], zero)
    p = numerator[:, :2] / 10
    torch.testing.assert_close(derivative, p * (1 - p))
    torch.testing.assert_close(fixed, numerator[:, 2:] / 10)


def test_relative_rotation_has_positive_lag_on_query(stein):
    rotate = stein["rotation"]
    q = torch.tensor([2.0, -1.0, 0.5, 1.0])
    k = torch.tensor([1.5, 0.25, -2.0, 0.3])
    freq = torch.tensor([0.7, 1.1])
    t, j = 11, 8
    left = rotate(q, (t * freq).cos(), (t * freq).sin())
    right = rotate(k, (j * freq).cos(), (j * freq).sin())
    relative = rotate(q, ((t - j) * freq).cos(), ((t - j) * freq).sin())
    torch.testing.assert_close(torch.dot(left, right), torch.dot(relative, k))
