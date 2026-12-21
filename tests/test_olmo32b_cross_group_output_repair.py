import pytest
import torch

from scripts.olmo32b_group_value_cross_group_repair import ridge_correction


@pytest.mark.parametrize("rows, columns", [(11, 4), (4, 11)])
def test_ridge_correction_solves_the_same_regularized_projection(rows, columns):
    random = torch.Generator().manual_seed(91)
    features = torch.randn((rows, columns), generator=random, dtype=torch.float64)
    features[:, -1] = 0
    residual = torch.randn((rows, 3), generator=random, dtype=torch.float64)
    ridge = 0.125

    correction = ridge_correction(features, residual, ridge)

    variance = features.square().mean(0)
    variance = variance.clamp_min(variance.mean() * 0.05 ** 2)
    gram = features.mT @ features + rows * ridge * torch.diag(variance)
    expected = torch.linalg.solve(gram, features.mT @ residual).mT
    torch.testing.assert_close(correction, expected)
    assert correction[:, -1].eq(0).all()
