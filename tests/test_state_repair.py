import torch

from drydistill.state_repair import at_original_radius, correction_target, rms


def test_norm_lift_preserves_predictive_direction_and_original_radius():
    y = torch.tensor([[1.0, 0.0, 2.0], [3.0, 1.0, -1.0]])
    gamma = torch.tensor([1.0, 0.5, 2.0])
    target = torch.tensor([[3.0, 2.0, 1.0], [0.5, 0.7, 2.0]])
    result = at_original_radius(y, target, gamma)
    torch.testing.assert_close(rms(result), rms(y))
    torch.testing.assert_close(result / rms(result), (target / gamma) / rms(target / gamma))
    torch.testing.assert_close(at_original_radius(y, torch.zeros_like(y), gamma), y)


def test_prenorm_target_subtracts_the_actual_student_skip():
    dense_raw = torch.tensor([[1.0, 0.0, 2.0]])
    teacher = torch.tensor([[3.0, 4.0, 5.0]])
    student_skip = torch.tensor([[1.5, 2.0, 3.0]])
    for a in (0.0, 0.5, 1.0):
        target = correction_target(dense_raw, student_skip, teacher, None, "transport", a)
        torch.testing.assert_close(student_skip + target, torch.lerp(student_skip + dense_raw, teacher, a))
