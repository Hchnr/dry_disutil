import torch

from scripts.fit_olmo31_sorting_ffn_margins import pullback


def test_readout_margin_gradient_passes_both_norms_with_near_zero_gains():
    rng = torch.Generator().manual_seed(417)
    down = torch.randn(3, 5, dtype=torch.float64, generator=rng).requires_grad_(True)
    skip = torch.randn(3, 5, dtype=torch.float64, generator=rng)
    readout_difference = torch.randn(3, 5, dtype=torch.float64, generator=rng)
    inner_gain = torch.tensor([0., 2.8e-5, -.12, .4, .9], dtype=torch.float64)
    outer_gain = torch.tensor([1.1, .7, .8, .4, 1.2], dtype=torch.float64)
    epsilon = 1.e-6

    def normalize(x, gain):
        return gain * x * torch.rsqrt(x.square().mean(-1, keepdim=True) + epsilon)

    final_residual = skip + normalize(down, inner_gain)
    logits = (normalize(final_residual, outer_gain) * readout_difference).sum()
    (expected,) = torch.autograd.grad(logits, down)
    final_gradient = pullback(final_residual.detach(), readout_difference, outer_gain, epsilon)
    actual = pullback(down.detach(), final_gradient, inner_gain, epsilon)

    torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)
