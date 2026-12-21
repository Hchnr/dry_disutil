import pytest
import torch

from drydistill.bf16_midpoint_rounding import coordinated_flips, matched_shuffle, midpoint_ties


def test_only_equal_distance_bf16_neighbors_can_move():
    left = torch.tensor([1., -1., .99609375, 0., 1., 2.], dtype=torch.bfloat16)
    right = torch.tensor([1.0078125, -.99609375, 1., 2., 1.015625, 2.], dtype=torch.bfloat16)
    base = ((left.float() + right.float()) * .5).to(left.dtype)
    ideal, step = midpoint_ties(left, right, base)
    assert torch.equal(step.ne(0), torch.tensor([True, True, True, False, False, False]))
    alternate = (base.float() + step).to(left.dtype)
    assert torch.equal((alternate.float() - ideal).abs(), (base.float() - ideal).abs())
    with pytest.raises(ValueError, match="nearest-even"):
        midpoint_ties(left, right, alternate)


def test_improvement_on_both_splits_and_shuffle_preserves_each_rows_move_histogram():
    generator = torch.Generator().manual_seed(8)
    left = torch.randn(12, 16, generator=generator).to(torch.bfloat16)
    directions = torch.where(torch.arange(16) % 2 == 0, torch.inf, -torch.inf).to(left.dtype)
    right = torch.nextafter(left, directions.expand_as(left))
    base = ((left.float() + right.float()) * .5).to(left.dtype)
    ideal, step = midpoint_ties(left, right, base)
    error = base.float() - ideal
    halves = tuple(torch.randn(8, 16, generator=generator) for _ in range(2))
    chosen = coordinated_flips(error, step, halves, seed=5, block_width=6)
    placebo = matched_shuffle(step, chosen, seed=4)
    assert chosen.any() and (chosen ^ placebo).any()
    assert torch.equal((step * chosen).sort(1).values, (step * placebo).sort(1).values)
    for inputs in halves:
        x = torch.nn.functional.normalize(inputs, dim=-1)
        assert ((error + chosen * step) @ x.T).square().sum() < (error @ x.T).square().sum()
