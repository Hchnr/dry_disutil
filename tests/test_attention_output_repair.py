import torch

from drydistill.attention_output_repair import conditional_output, fit_output_head, mean_rotary


def test_expected_value_coefficient_matches_position_enumeration():
    torch.manual_seed(82)
    query, key, value = (torch.randn(2, 4, 5) for _ in range(3))
    factor = torch.randn(5, 5)
    covariance = factor @ factor.T
    frequencies = torch.tensor([0.93, 0.21])
    phase = mean_rotary(frequencies, length=13, window=5)
    estimate = conditional_output(query, key, value, covariance, phase, scale=0.7, self_mass=0.2)
    reference = 0.2 * value
    weights = torch.tensor([12, 11, 10, 9])
    partner = torch.cat((-query[:, 2:], query[:, :2]), dim=1)
    for lag, count in enumerate(weights, 1):
        theta = frequencies.repeat(2) * lag
        rotated = theta.cos()[None, :, None] * query + theta.sin()[None, :, None] * partner
        reference += 0.8 * 0.7 * (count / weights.sum()) * (value @ covariance @ key.mT @ rotated)
    torch.testing.assert_close(estimate, reference)


def test_fold_recovers_known_attention_feature_change():
    torch.manual_seed(83)
    observed, original = (torch.randn(2, 3, 3, dtype=torch.double) for _ in range(2))
    perturbation = 0.1 * torch.randn(2, 3, 3, dtype=torch.double)
    target = observed + perturbation @ observed
    covariance = torch.eye(3, dtype=torch.double)
    mean = torch.randn(3, dtype=torch.double)
    update = fit_output_head(target, observed, observed, original, covariance, mean, self_mass=1, ridge=1e-12)
    torch.testing.assert_close(update, original @ perturbation, atol=1e-9, rtol=1e-9)
