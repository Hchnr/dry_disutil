import torch

from drydistill.moment_repair import moment_coordinates, ridge_from_features
from drydistill.weight_moments import Gaussian, quadrature, swiglu_moments


def test_low_rank_ridge_matches_dense_normal_equations():
    rng = torch.Generator().manual_seed(4812)
    features = torch.randn(9, 4, generator=rng, dtype=torch.float64)
    innovation = torch.rand(9, generator=rng, dtype=torch.float64)
    down = torch.randn(3, 9, generator=rng, dtype=torch.float64)
    keep = torch.tensor([0, 2, 5, 6, 8])
    omit = torch.tensor([1, 3, 4, 7])
    penalty = 0.2

    gram = features @ features.T + torch.diag(innovation)
    reference = gram[keep][:, keep].clone()
    reference.diagonal().add_(penalty * reference.diagonal().mean())
    expected = torch.linalg.solve(reference, gram[keep][:, omit] @ down[:, omit].T)

    fitted, metrics = ridge_from_features(features, innovation, down, keep, penalty)

    torch.testing.assert_close(fitted, down[:, keep] + expected.T)
    difference = down.clone()
    difference[:, keep] -= fitted
    initial_energy = torch.trace(down[:, omit] @ gram[omit][:, omit] @ down[:, omit].T)
    remaining_energy = torch.trace(difference @ gram @ difference.T)
    torch.testing.assert_close(
        torch.tensor(metrics["predicted_relative_error"], dtype=torch.float64),
        remaining_energy / initial_energy,
    )


def test_surrogate_gram_preserves_marginal_channel_energy():
    rng = torch.Generator().manual_seed(4101)
    covariance_root = torch.randn(4, 4, generator=rng, dtype=torch.float64)
    mean = torch.randn(4, generator=rng, dtype=torch.float64)
    dist = Gaussian(mean, covariance_root @ covariance_root.T)
    gate, up = torch.randn(2, 7, 4, generator=rng, dtype=torch.float64)
    moments = swiglu_moments(gate, up, dist, *quadrature("cpu", torch.float64))

    coordinates, innovation, _ = moment_coordinates(gate, up, dist, moments)

    torch.testing.assert_close(coordinates.square().sum(1) + innovation, moments.second)
    assert torch.all(innovation >= 0)
