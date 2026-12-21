from pathlib import Path
from runpy import run_path


def test_generation_guard_rejects_low_nll_repetition(monkeypatch):
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    monkeypatch.syspath_prepend(str(scripts))
    summarize = run_path(str(scripts / "query_greedy_trajectory.py"))["summarize_generation"]
    plan = {"synthetic_tokens": 128, "generation_guard": {"min_mean_nll_reduction_nats": 0.2,
            "min_distinct_fourgrams": 0.65, "max_single_token_share": 0.25}}
    repeated = [i % 26 for i in range(128)]
    unique = list(range(128))
    summary = summarize(repeated, [0.4] * 128, 1.9, plan)
    assert summary["nll_reduction"] > 1.4
    assert summary["max_single_token_share"] < 0.25
    assert summary["distinct_fourgrams"] == 26 / 125
    assert not summary["eligible"]
    assert summarize(unique, [0.4] * 128, 1.9, plan)["eligible"]
