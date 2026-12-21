import torch

from scripts.fit_olmo31_sorting_gate_nullspace import append_independent_rows
from scripts.fit_olmo31_sorting_gate_transport import select_rows, silu_derivative


def test_gate_derivative_matches_silu_autograd():
    x = torch.linspace(-12, 12, 101, dtype=torch.float64, requires_grad=True)
    expected, = torch.autograd.grad(torch.nn.functional.silu(x).sum(), x)
    assert torch.allclose(silu_derivative(x.detach()), expected, atol=1e-14)


def test_support_uses_protected_response_not_only_source_magnitude():
    source = torch.tensor([[1., 2., 2.]])
    protected = torch.tensor([[1., 100., 1.]])
    assert select_rows(source, protected, 2, .1).tolist() == [0, 2]


def test_nullspace_basis_discards_dependent_rows_and_preserves_projection():
    rows = torch.tensor([[1., 0., 0.], [2., 0., 0.], [1., 1., 0.], [0., 0., 0.]], dtype=torch.float64)
    axes = append_independent_rows(rows[:0], rows)
    assert axes.shape == (2, 3)
    assert torch.allclose(axes @ axes.T, torch.eye(2, dtype=axes.dtype))
    moved = torch.tensor([[1., 2., 3.]], dtype=axes.dtype)
    projected = moved - (moved @ axes.T) @ axes
    assert torch.allclose(rows @ projected.T, torch.zeros((4, 1), dtype=axes.dtype))
