from pathlib import Path
from runpy import run_path

import torch


def load_script(monkeypatch):
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    monkeypatch.syspath_prepend(str(scripts))
    return run_path(str(scripts / "query_surprisal_swaps.py"))


def test_low_surprisal_uses_only_targets_preceding_each_query(monkeypatch):
    split = load_script(monkeypatch)["split_queries"]
    losses = torch.arange(40, dtype=torch.float64)
    positions = torch.tensor([8, 12])
    low, rest, rolling = split(losses, positions, width=4, count=1)
    assert low.tolist() == [8]
    assert rest.tolist() == [12]
    assert rolling.tolist() == [4.5, 8.5]
    changed = losses.clone()
    changed[7:] += 200  # Index 7 is the loss of predicting target 8.
    _, _, revised = split(changed, positions, width=4, count=1)
    assert revised[0] == rolling[0]
    assert revised[1] > rolling[1]


def test_noncontiguous_groups_reconstruct_original_fisher_and_blend(monkeypatch):
    script = load_script(monkeypatch)
    rng = torch.Generator().manual_seed(21)
    q, k, rq, rk = (torch.randn(2, 10, 4, dtype=torch.float64, generator=rng) for _ in range(4))
    first, second = (torch.tensor(x) for x in ((2, 7), (3, 4, 5, 6, 8, 9)))
    covariance = script["body_covariance"]
    group = torch.stack([covariance(q, k, rq, rk, 0.5, 4, p) for p in (first, second)], dim=1)
    full = covariance(q, k, rq, rk, 0.5, 4, torch.arange(2, 10))
    torch.testing.assert_close(group[:, 0] * 0.25 + group[:, 1] * 0.75, full)
    prior = torch.tensor([[0.7, 0.3], [0.4, 0.6]], dtype=torch.float64)
    mixed = script["conditioned_objective"](group, prior, 0.25, 0.5)
    torch.testing.assert_close(mixed[:, 0] * 0.25 + mixed[:, 1] * 0.75,
                               script["normalized_gram"](full, prior))
