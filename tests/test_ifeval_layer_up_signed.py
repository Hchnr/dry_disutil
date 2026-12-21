import torch

from scripts.ifeval_layer_up_signed import fit_up


def test_signed_up_fit_uses_the_natural_gate_and_matches_zero_guard_target():
    inputs = torch.eye(2)
    natural_gate = torch.tensor([[2.0, -1.0], [3.0, 4.0]])
    targets = torch.tensor([[2.0, 3.0], [0.0, 0.0]])
    update = fit_up(inputs, natural_gate, targets, torch.tensor([1.0, 2.0]), rank=2, ridge=0.0)
    torch.testing.assert_close(update, torch.tensor([[1.0, 0.0], [-3.0, 0.0]]))
    torch.testing.assert_close(natural_gate * (inputs @ update.T), targets)
