import torch

from scripts.ifeval_layer_code_guard import protected_projection


def test_projection_removes_the_code_activation_span_without_mutating_its_complement():
    inputs = torch.tensor([[1.0, 1.0, 0.0], [2.0, 2.0, 0.0], [0.0, 0.0, 1.0]])
    original = torch.tensor([[3.0, -1.0, 2.0], [1.0, 2.0, 3.0]])
    update, rank = protected_projection(original, inputs, 1e-6)
    assert rank == 2
    torch.testing.assert_close(inputs @ update.T, torch.zeros((3, 2)))
    complement = torch.tensor([1.0, -1.0, 0.0])
    torch.testing.assert_close(update @ complement, original @ complement)
