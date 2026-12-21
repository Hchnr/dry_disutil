from pathlib import Path
from runpy import run_path

import pytest
import torch


@pytest.fixture()
def joint(monkeypatch):
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    monkeypatch.syspath_prepend(str(scripts))
    return run_path(str(scripts / "query_lag_joint.py"))


def test_seed_gradient_matches_headwise_weighted_kl(joint):
    random = torch.Generator().manual_seed(88)
    target = torch.randn(4, 9, generator=random)
    current = torch.randn(4, 9, generator=random)
    shape = torch.ones(3, 4, 9, dtype=torch.bool)
    shape[1, :, 3:] = False
    shape[2, :, :3] = False
    weight = torch.tensor([0.5, 0.25, 0.25])
    p, entropy, gradient = joint["exact_objective"](target, current, shape, weight)
    direction = torch.randn(4, 9, generator=random)
    eps = 0.002
    probe = torch.stack((current + eps * direction, current - eps * direction))
    values = joint["kl_batches"](probe, shape, weight, p, entropy)
    actual = (values[0] - values[1]) / (2 * eps)
    torch.testing.assert_close(actual, (gradient * direction).sum(-1), rtol=1e-3, atol=1e-4)


def test_shortlist_matches_both_cost_and_active_type(joint):
    importance = torch.tensor([0.0, 1.0, 2.0, 3.0, 4.0, 5.0])
    energy = torch.zeros(2, len(importance))
    energy[:, 5] = 1.0
    cost = torch.tensor([1, 1, 2, 2, 1, 1])
    active = torch.tensor([False, False, True, False, True, False])
    removed = torch.tensor([True, False, True, False, True, False])
    choice = joint["candidate_pairs"](importance, energy, cost, active, removed, 3, 0.002)
    assert choice.tolist() == [[0, 1]]
