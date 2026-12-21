"""Exercise the native tie and one-sided margin rules for math protection."""

import torch

from scripts.fit_olmo31_long_math_guard import choose_constraints, competing, solve


def test_native_ties_choose_the_lower_token_id():
    scores = torch.tensor([[1., 2., 2.], [1., 2., 2.]])
    ids = torch.tensor([[1, 9, 7], [1, 9, 7]])
    top = torch.tensor([9, 7])
    pos = torch.tensor([1, 2])
    gap, rival, wrong = competing(scores, ids, top, pos)
    assert gap.tolist() == [0, 0]
    assert rival.tolist() == [7, 9]
    assert wrong.tolist() == [True, False]


def test_edit_an_attacking_row_in_the_protection_nullspace():
    h = torch.tensor([[1., 0.]])
    ids = torch.tensor([[3, 7]])
    initial = torch.tensor([[1.25, 1.]])
    native_gap, _, _ = competing(torch.tensor([[.5, 1.]]), ids, torch.tensor([7]), torch.tensor([1]))
    active = {}
    n, _ = choose_constraints(
        active, h, initial, ids, initial, torch.tensor([7]), torch.tensor([1]),
        native_gap, torch.zeros((1, 2)), torch.tensor([3]),
        {"active_per_round": 10, "math_margin": .125}, {"ulp_padding": .0})
    update, binding = solve(active, h, torch.tensor([[0.], [1.]], dtype=torch.float64), 1e-6)
    assert n == binding == 1
    torch.testing.assert_close(update, torch.tensor([[-.375, 0.]]), atol=1e-6, rtol=1e-6)
