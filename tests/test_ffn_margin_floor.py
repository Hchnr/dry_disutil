import torch

from drydistill.ffn_margin_floor import margin_floor_update


def test_margin_floor_leaves_satisfied_direction_free():
    x = torch.tensor([[1., 0.], [1., 0.]], dtype=torch.float64)
    gradients = torch.tensor([[1., 0.], [0., 1.]])
    requested = torch.tensor([2., -1.])
    updated, active = margin_floor_update(x, x, torch.ones(2), gradients, requested, 1e-8)
    torch.testing.assert_close(updated, torch.tensor([[2., 0.], [0., 0.]]))
    assert active == 1
