from types import SimpleNamespace

import torch

from scripts.selective_column_merge import column_coefficients, one_projection


def test_column_coefficients_require_private_and_high_energy_updates():
    code = torch.tensor([[4.0, 0.1, 0.1, 1.0]])
    instruct = torch.tensor([[0.1, 4.0, 0.0, 1.0]])
    result = column_coefficients(code, instruct)
    torch.testing.assert_close(result, torch.tensor([0.75, 0.25, 0.5, 0.5]))
    torch.testing.assert_close(column_coefficients(instruct, code), 1 - result)
    torch.testing.assert_close(column_coefficients(code, code), torch.full((4,), 0.5))


def test_shuffled_control_preserves_coefficient_histogram():
    code = torch.tensor([[4.0, 0.1, 0.1, 1.0]])
    instruct = torch.tensor([[0.1, 4.0, 0.0, 0.9]])
    args = SimpleNamespace(quantile=0.75, ownership=0.8, owner_weight=0.75)
    (actual, shuffled), diagnostics = one_projection(code, instruct, torch.zeros_like(code), args, seed=10)
    inferred = [(x - instruct) / (code - instruct) for x in (actual, shuffled)]
    assert diagnostics["code_columns"] == diagnostics["if_columns"] == 1
    assert actual.shape == shuffled.shape == code.shape
    assert all(torch.isfinite(out).all() for out in (actual, shuffled))
    expected = torch.tensor([0.25, 0.5, 0.5, 0.75])
    for row in inferred:
        torch.testing.assert_close(row.flatten().sort().values, expected)
