from pathlib import Path
from runpy import run_path
from types import SimpleNamespace

import torch


def test_batched_document_costs_are_independent(monkeypatch):
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    monkeypatch.syspath_prepend(str(scripts))
    score = run_path(str(scripts / "query_body_pool.py"))["plane_scores"]
    rng = torch.Generator().manual_seed(13)
    norm = SimpleNamespace(weight=torch.tensor([0.0, 0.2, 0.7, 0.3, 0.4, 0.0, 0.8, 0.1]))
    attention = SimpleNamespace(q_norm=norm, k_norm=norm, head_dim=4, scaling=0.5, sliding_window=4)
    vectors = {key: torch.randn(2, 7, 8, generator=rng) for key in ("q", "k")}
    phase = torch.arange(7, dtype=torch.float32)[None, :, None] * torch.tensor([0.13, 0.27] * 2)
    position = (phase.cos(), phase.sin())
    pooled = score(attention, vectors, position, 3)
    separate = [score(attention, {key: value[i:i + 1] for key, value in vectors.items()}, position, 3) for i in range(2)]
    for index in range(2):
        torch.testing.assert_close(pooled[index], torch.cat([item[index] for item in separate], dim=0))
