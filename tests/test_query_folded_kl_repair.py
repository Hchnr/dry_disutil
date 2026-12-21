import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from query_c4_copy_diagnostic import previous_match_lag
from query_folded_kl_repair import RetainedUpdate, grouped_log_probs

from drydistill.eval_score import wiki_windows
from drydistill.query_compact import CompactProjection


def test_grouped_log_probs_keeps_exact_tail_mass():
    logits = torch.tensor([[1.0, 3.0, -2.0, 1.5], [2.0, -1.0, 0.0, 4.0]], requires_grad=True)
    positions = torch.tensor([[1, 0], [2, 1]])
    raw = logits.softmax(-1)
    expected = torch.stack((raw[0, [1, 0, 2]], raw[1, [2, 1, 0]]))
    expected = expected + torch.stack((raw[0, 3], raw[1, 3]))[:, None] * torch.tensor([0, 0, 1])
    grouped = grouped_log_probs(logits, positions)
    torch.testing.assert_close(grouped.exp(), expected)
    grouped.sum().backward()
    assert torch.isfinite(logits.grad).all()


def test_folding_retained_update_preserves_discarded_coordinates_and_projection_count():
    generator = torch.Generator().manual_seed(23)
    projection = CompactProjection(3, 5, [0, 2], 1)
    with torch.no_grad():
        projection.weight.copy_(torch.randn(3, 3, generator=generator))
    sketch = projection.weight[2].clone()
    update = RetainedUpdate(projection, 2, generator)
    with torch.no_grad():
        update.left.fill_(1)
    update.constrain(0.012)
    factor_norm = (update.left @ update.right).norm()
    torch.testing.assert_close(factor_norm, projection.weight[:2].norm() * 0.012)
    hidden = torch.randn(4, 3, generator=generator)
    unfurled = update(hidden)
    merged = update.fold()
    torch.testing.assert_close(merged(hidden), unfurled)
    assert torch.equal(merged.weight[2], sketch)
    assert sum(t.numel() for t in merged.parameters()) == 9


def test_match_obeys_scoring_window_and_never_looks_ahead():
    ids = [1, 2, 3, 4, 9, 1, 2, 3, 4, 8]
    full, = wiki_windows('a', ids, len(ids))
    assert previous_match_lag(full, 4).tolist() == [0, 0, 0, 0, 0, 0, 0, 5, 0]
    windows = list(wiki_windows('a', ids, 6))
    assert all(not previous_match_lag(window, 4).any() for window in windows)
