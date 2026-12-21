import torch

from scripts.ifeval_rollout_margin import fit_edit, margin_targets, rms_backward


def test_margin_kernel_preserves_guard_inputs_and_realizes_signed_updates():
    guards = torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float64)
    inputs = torch.tensor([[1.0, 1.0, 0.0], [1.0, 0.0, 1.0]], dtype=torch.float64)
    directions = torch.tensor([[1.0, 0.0], [0.0, 1.0]], dtype=torch.float64)
    target = torch.tensor([3.0, -2.0], dtype=torch.float64)
    edit, ridge, _ = fit_edit(inputs, guards, directions, target, 0.05, 1e-6)
    assert ridge == 0.05
    torch.testing.assert_close(guards @ edit.T, torch.zeros((1, 2), dtype=torch.float64))
    torch.testing.assert_close((directions * (inputs @ edit.T)).sum(1), target / 1.05)


def test_dual_rms_backward_matches_autograd():
    hidden = torch.tensor([[1.0, 2.5, -4.0], [3.0, -2.0, 1.0]], dtype=torch.float64, requires_grad=True)
    scale = torch.tensor([0.3, 0.6, 1.2], dtype=torch.float64)
    direction = torch.tensor([[0.3, 1.2, -0.9], [-0.3, 1.1, 2.4]], dtype=torch.float64)
    epsilon = 1e-6
    normed = hidden * (hidden.square().mean(1, keepdim=True) + epsilon).rsqrt() * scale
    expected = torch.autograd.grad((normed * direction).sum(), hidden)[0]
    torch.testing.assert_close(rms_backward(hidden.detach(), scale, direction, epsilon), expected)


def test_margin_uses_highest_student_alternative_to_donor_winner():
    student = torch.tensor([[0.5, 0.75, 0.0], [1.0, 0.1, 0.2]])
    teacher = torch.tensor([[1.0, 0.25, 0.0], [0.2, 0.1, 0.0]])
    winner, other, desired, _, _, mask = margin_targets(student, teacher, 0.125, 0.75)
    assert winner.tolist() == [0, 0]
    assert other.tolist() == [1, 2]
    assert mask.tolist() == [True, False]
    torch.testing.assert_close(desired, torch.tensor([0.75, 0.0]))
