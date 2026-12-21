import torch
from torch.nn.functional import silu

from drydistill.weight_moments import (
    Gaussian,
    embedding_gaussian,
    ff_metric_and_residual,
    guarded_priority,
    hybrid_energy,
    ordered_keep,
    orient_embedding,
    quadrature,
    swiglu_moments,
)


def test_embedding_prior_agrees_with_population_moments():
    vocab = torch.tensor([[3.0, 1.0], [0.5, 2.0], [-1.0, 0.0], [4.0, -2.0]])
    prior = embedding_gaussian(vocab, chunk=2)
    torch.testing.assert_close(prior.mean, vocab.mean(0))
    torch.testing.assert_close(prior.covariance, torch.cov(vocab.T, correction=0))


def test_embedding_flip_preserves_spectrum_and_coordinate_magnitudes():
    rng = torch.Generator().manual_seed(15)
    vocab = torch.randn(40, 8, generator=rng)
    original = embedding_gaussian(vocab)
    flipped = orient_embedding(original, "flip", seed=62)
    torch.testing.assert_close(flipped.mean.abs(), original.mean.abs())
    torch.testing.assert_close(flipped.covariance.diag(), original.covariance.diag())
    torch.testing.assert_close(
        torch.linalg.eigvalsh(flipped.covariance),
        torch.linalg.eigvalsh(original.covariance),
    )
    assert not torch.equal(flipped.covariance, original.covariance)


def test_swiglu_conditional_quadrature_matches_gaussian_monte_carlo():
    gen = torch.Generator().manual_seed(9213)
    mean = torch.tensor([0.43, -0.9], dtype=torch.float64)
    root = torch.tensor([[0.7, 0.0], [0.58, 0.42]], dtype=torch.float64)
    x = Gaussian(mean, root @ root.T)
    gate = torch.tensor([[1.0, -0.2], [0.6, 0.4]], dtype=mean.dtype)
    up = torch.tensor([[0.5, 0.4], [-0.9, 0.1]], dtype=mean.dtype)
    sample = torch.randn(400_000, 2, dtype=mean.dtype, generator=gen) @ root.T + mean
    sample_gate, sample_up = sample @ gate.T, sample @ up.T
    hidden = silu(sample_gate) * sample_up
    sigma = sample_gate.sigmoid()
    gate_grad = (sigma + sample_gate * sigma * (1 - sigma)) * sample_up
    predicted = swiglu_moments(gate, up, x, *quadrature("cpu", mean.dtype))
    torch.testing.assert_close(predicted.mean, hidden.mean(0), atol=0.002, rtol=0.01)
    torch.testing.assert_close(predicted.second, hidden.square().mean(0), atol=0.002, rtol=0.02)
    torch.testing.assert_close(predicted.gate_gradient, gate_grad.mean(0), atol=0.001, rtol=0.01)
    torch.testing.assert_close(predicted.up_gradient, silu(sample_gate).mean(0), atol=0.001, rtol=0.01)


def test_single_channel_residual_covariance_matches_gaussian_monte_carlo():
    gen = torch.Generator().manual_seed(7391)
    mean = torch.tensor([0.3, 0.1], dtype=torch.float64)
    root = torch.tensor([[0.8, 0.0], [0.2, 0.9]], dtype=mean.dtype)
    x = Gaussian(mean, root @ root.T)
    gate = torch.tensor([[0.8, 0.6]], dtype=mean.dtype)
    up = torch.tensor([[0.1, 0.4]], dtype=mean.dtype)
    down = torch.tensor([[0.9], [-0.5]], dtype=mean.dtype)
    moments = swiglu_moments(gate, up, x, *quadrature("cpu", mean.dtype))
    metric, residual = ff_metric_and_residual(x, x, gate, up, down, moments, None)
    sample = torch.randn(400_000, 2, dtype=mean.dtype, generator=gen) @ root.T + mean
    observed = sample + (silu(sample @ gate.T) * (sample @ up.T)) @ down.T
    torch.testing.assert_close(metric, down.square().sum(0))
    torch.testing.assert_close(residual.mean, observed.mean(0), atol=0.003, rtol=0.01)
    torch.testing.assert_close(residual.covariance, torch.cov(observed.T), atol=0.005, rtol=0.02)


def test_hybrid_is_invariant_to_score_units():
    text = torch.tensor([1.0, 2.0, 3.0])
    prior = torch.tensor([3.0, 2.0, 1.0])
    torch.testing.assert_close(hybrid_energy(text, prior, 1), torch.full((3,), 1 / 3))
    torch.testing.assert_close(hybrid_energy(130 * text, 0.005 * prior, 4), hybrid_energy(text, prior, 4))


def test_guarded_priority_reserves_budget_without_disrupting_other_scores():
    observed = torch.arange(150, dtype=torch.float)
    prior = -observed
    keep = ordered_keep(guarded_priority(observed, prior, 100), 100)
    assert keep.tolist() == [0, *range(51, 150)]
