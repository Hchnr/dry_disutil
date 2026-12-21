import torch

from drydistill.phase_transfer import fold_into_bf16, protected_solver, rmsnorm_vjp


def test_rmsnorm_adjoint_matches_autograd():
    x = torch.tensor([[1.0, 2.0, -1.0], [-3.0, 1.0, 2.0]], dtype=torch.float64, requires_grad=True)
    gain = torch.tensor([1.5, 0.7, 2.0], dtype=x.dtype)
    direction = torch.tensor([[0.5, -1.0, 2.0], [-3.0, 1.0, -4.0]], dtype=x.dtype)
    epsilon = 1e-5
    normal = gain * x * (x.square().mean(dim=1, keepdim=True) + epsilon).rsqrt()
    (actual,) = torch.autograd.grad((normal * direction).sum(), x)
    torch.testing.assert_close(rmsnorm_vjp(x, gain, epsilon, direction), actual)


def test_protected_phase_fold_keeps_guard_and_moves_only_editable_states():
    keys = torch.tensor([[1.0, 2.0, 0.0], [1.0, 0.0, 2.0]])
    guard = torch.tensor([[1.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
    desired = torch.tensor([[2.0, -1.0], [-1.0, 2.0]])
    original = torch.tensor([[0.5, -0.5, 0.25], [0.25, 0.5, 0.5]], dtype=torch.bfloat16)
    solver, stats = protected_solver(keys, guard, singular_floor=1e-4, ridge_relative=0.01)
    fitted, trace = fold_into_bf16(original, keys, desired, solver, correction_passes=2, correction_fraction=0.5)
    shift = fitted.float() - original.float()
    assert stats["protected_rank"] == 1
    assert fitted.dtype == torch.bfloat16
    torch.testing.assert_close(guard @ shift.T, torch.zeros_like(desired))
    torch.testing.assert_close(keys @ shift.T, desired, atol=0.02, rtol=0)
    assert trace[-1] <= trace[0]
