import torch

from scripts import fit_olmo3_shape_projected_readout as fit


def test_projected_ridge_annihilates_fitted_layout_differences():
    diff = torch.tensor([[1., 0., 0.], [0.5, 1., 0.], [-1., 2., 0.]], dtype=torch.float64)
    mean = torch.tensor([[1., 0., 2.], [2., 1., 3.], [0., 1., 4.]], dtype=torch.float64)
    weights = torch.tensor([.25, .5, .25], dtype=torch.float64)
    targets = torch.tensor([[.3, -.1], [.2, .1], [.5, .2]], dtype=torch.float64)

    basis, _ = fit.layout_basis(diff, weights, 1e-9)
    projected = fit.remove_directions(mean, basis)
    ordinary, _ = fit.solve(mean, weights, targets)
    robust, _ = fit.solve(projected, weights, targets)

    assert basis.shape == (2, 3)
    assert (diff @ ordinary.T).abs().max() > .01
    torch.testing.assert_close(diff @ robust.T, torch.zeros((3, 2), dtype=diff.dtype), atol=1e-13, rtol=0)
    torch.testing.assert_close(projected[:, 2], mean[:, 2], atol=0, rtol=0)
    assert (projected @ robust.T).abs().max() > .01


def test_identical_layouts_produce_null_span_and_same_solve():
    h = torch.tensor([[1., 2., 0.], [1., 0., 3.]], dtype=torch.float64)
    w = torch.ones(2, dtype=h.dtype)
    y = torch.tensor([[.1], [.2]], dtype=h.dtype)

    basis, singular = fit.layout_basis(torch.zeros_like(h), w, 1e-9)
    native, _ = fit.solve(h, w, y)
    projected, _ = fit.solve(fit.remove_directions(h, basis), w, y)

    assert basis.shape == (0, h.shape[1])
    torch.testing.assert_close(singular, torch.zeros(len(h), dtype=h.dtype), atol=0, rtol=0)
    torch.testing.assert_close(projected, native, atol=0, rtol=0)
