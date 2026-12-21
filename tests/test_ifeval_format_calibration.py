import torch

from scripts.ifeval_format_calibration import anchored_ridge


def test_anchored_output_edit_learns_only_off_neutral_span():
    active = torch.tensor([[1.0, 1.0, 0.0], [2.0, 0.0, 1.0]], dtype=torch.float64)
    neutral = torch.tensor([[1.0, 0.0, 0.0], [2.0, 0.0, 0.0]], dtype=torch.float64)
    target = torch.tensor([[2.0, 1.0], [1.0, 3.0]], dtype=torch.float64)
    weights, rank, penalty = anchored_ridge(active, neutral, target, 0.05, 1e-6)
    assert rank == 1
    assert penalty == 0.05
    torch.testing.assert_close(neutral @ weights.T, torch.zeros(2, 2, dtype=neutral.dtype))
    assert (active @ weights.T - target).square().mean() < target.square().mean() * 0.01
