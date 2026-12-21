from pathlib import Path
from runpy import run_path

import torch


def load_script(monkeypatch):
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    monkeypatch.syspath_prepend(str(scripts))
    return run_path(str(scripts / "query_robust_head_groups.py"))


def test_grouped_fisher_reconstructs_both_means(monkeypatch):
    script = load_script(monkeypatch)
    rng = torch.Generator().manual_seed(11)
    q, k, rq, rk = (torch.randn(2, 10, 4, dtype=torch.float64, generator=rng) for _ in range(4))
    groups = script["grouped_score"]([2, 6, 10])(q, k, rq, rk, 0.5, 4, 2).transpose(0, 1)
    overall = script["body_gram"](q, k, rq, rk, 0.5, 4, first_query=2)
    torch.testing.assert_close(groups.mean(dim=-3), overall)
    prior = torch.tensor([[0.5, 3.0], [1.0, 2.0]], dtype=torch.float64)
    mixed = script["grouped_objective"](groups, prior, 0.5)
    torch.testing.assert_close(mixed.mean(dim=-3), script["normalized_gram"](overall, prior))


def test_selects_an_equal_cost_swap_despite_cheaper_wrong_budget_candidate(monkeypatch):
    script = load_script(monkeypatch)
    diagonal = torch.tensor([[1.8, 1.2, 0.05], [0.2, 0.8, 0.05], [1.2, 1.2, 0.05], [0.8, 0.8, 0.05]])
    objective = torch.diag_embed(diagonal)[None, None]
    prior = torch.ones(1, 1, 3)
    costs = torch.tensor([[[1, 1, 2]]])
    anchor = torch.tensor([[[True, False, False]]])
    plan = {"max_swaps": 128, "max_priority_ratio": 2.0, "min_relative_worst_group_drop": 0.005,
            "max_relative_mean_group_increase": 0.01}
    selected, swaps, count = script["choose_swaps"](objective, prior, costs, prior.bool(), anchor, plan)
    assert count == len(swaps) == 1
    assert selected.tolist() == [[[False, True, False]]]
    assert (selected * costs).sum() == (anchor * costs).sum()
