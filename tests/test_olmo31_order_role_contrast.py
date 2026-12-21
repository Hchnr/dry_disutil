import torch

from scripts.fit_olmo31_order_role_contrast import contrast_axis, positive_min_norm


def test_role_axis_protects_common_state_and_fits_index_activity():
    index = torch.tensor([[1., 2., 0., 1.], [3., 2., -1., 0.]], dtype=torch.float64)
    contrast = torch.tensor([[1., 4., 0., 0.], [0., 4., 1., 0.]], dtype=torch.float64)
    nuisance = torch.tensor([[1., 0., 0., 0.], [0., 0., 1., 0.]], dtype=torch.float64)
    axis, null_rank, contrast_rank, _ = contrast_axis(index, contrast, nuisance, .02)
    assert (null_rank, contrast_rank) == (2, 1)
    assert torch.allclose(nuisance @ axis, torch.zeros(2, dtype=axis.dtype), atol=1e-10)
    assert torch.allclose(index @ axis, torch.full((2,), 2 / 2.02, dtype=axis.dtype), atol=1e-10)


def test_minimum_norm_solver_respects_directional_constraints():
    gradient = torch.tensor([[2., 0.], [0., 4.]], dtype=torch.float64)
    rhs = torch.tensor([2., 8.], dtype=torch.float64)
    actual, _ = positive_min_norm(gradient, rhs)
    assert torch.allclose(actual, torch.tensor([1., 2.], dtype=torch.float64), atol=1e-8)
