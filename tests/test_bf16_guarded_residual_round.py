import torch
from torch.nn import functional as F

from drydistill.bf16_guard_cells import cell_borders, polish_guard_cells
from drydistill.bf16_guarded_residual_round import round_with_guards


def test_alternative_bf16_neighbors_can_protect_a_guard_without_changing_anchor():
    base = torch.ones((1, 2), dtype=torch.bfloat16)
    ideal = torch.tensor([[1.0043, 1.020]])
    guards = torch.tensor([[1., 0.]] * 4, dtype=torch.bfloat16)
    anchors = torch.tensor([[0., 1.]], dtype=torch.bfloat16)
    before = ideal.to(torch.bfloat16)
    rounded, choices = round_with_guards(base, ideal, guards, anchors, seed=12)
    assert choices == 1
    assert torch.equal(F.linear(guards, rounded), F.linear(guards, base))
    assert torch.equal(F.linear(anchors, rounded), F.linear(anchors, before))


def test_guard_output_cell_contains_original_continuous_value():
    base = torch.ones((1, 3), dtype=torch.bfloat16)
    guards = torch.tensor([[1., 1., 0.]] * 4, dtype=torch.bfloat16)
    anchors = torch.tensor([[0., 0., 1.]], dtype=torch.bfloat16)
    low, high = cell_borders(base, guards)
    assert (low < 0).all() and (high > 0).all()
    ideal = torch.tensor([[1.005, 1.005, 1.020]])
    candidate, _ = polish_guard_cells(base, ideal, guards, anchors, seed=12)
    assert torch.equal(F.linear(guards, candidate), F.linear(guards, base))
    assert torch.equal(F.linear(anchors, candidate), F.linear(anchors, ideal.to(torch.bfloat16)))
