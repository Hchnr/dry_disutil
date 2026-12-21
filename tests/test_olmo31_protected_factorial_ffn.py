import torch

from scripts.olmo31_protected_factorial_ffn import recompile


def test_recovers_code_response_in_math_nullspace():
    delta = torch.tensor([[2., 1., -0.5], [-1., 3., 4.]], dtype=torch.float64)
    math = torch.tensor([[1., 0., 0.], [2., 0., 0.]], dtype=torch.float64)
    code = torch.tensor([[1., 1., 0.], [0., 0., 1.]], dtype=torch.float64)

    result, rank = recompile(delta, math, code, cap=2, ridge=1e-10)

    assert rank == 1
    torch.testing.assert_close(result @ math.T, torch.zeros((2, 2), dtype=delta.dtype))
    torch.testing.assert_close(result @ code.T, delta @ code.T)


def test_fitted_code_response_extends_outside_its_axis_without_modifying_protection():
    delta = torch.tensor([[1., 3., 4., 5.]], dtype=torch.float64)
    math = torch.tensor([[0., 1., 0., 0.], [0., 0., 1., 0.]], dtype=torch.float64)
    code = torch.tensor([[1., 1., 1., 0.]], dtype=torch.float64)
    held = torch.tensor([[2., 2., 2., 1.]], dtype=torch.float64)

    result, rank = recompile(delta, math, code, cap=2, ridge=1e-10)

    assert rank == 2
    torch.testing.assert_close(result @ math.T, torch.zeros((1, 2), dtype=delta.dtype))
    torch.testing.assert_close(result @ held.T, delta @ held.T)
