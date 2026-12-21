import torch
from torch.nn import functional as F

from drydistill.value_compact import CompactOutput, CompactValues, allocate, product_factors


def test_factorization_preserves_the_head_operator_and_best_rank_residual():
    rng = torch.Generator().manual_seed(15)
    value = torch.randn(2, 4, 12, generator=rng, dtype=torch.float64)
    output = torch.randn(2, 12, 4, generator=rng, dtype=torch.float64)
    first, second, spectrum = product_factors(value, output)
    product = output @ value
    torch.testing.assert_close(second @ first, product)
    residual = product - second[..., :2] @ first[..., :2, :]
    torch.testing.assert_close(residual.square().sum(dim=(1, 2)), spectrum[:, 2:].square().sum(dim=-1))


def test_value_compaction_preserves_head_order_and_counts_operators():
    values = CompactValues(3, [2, 1], head_dim=4)
    output = CompactOutput(3, [2, 1], head_dim=4)
    x = torch.randn(1, 5, 3, generator=torch.Generator().manual_seed(10))
    compact = F.linear(x, values.weight)
    padded = values(x).reshape(1, 5, 2, 4)
    torch.testing.assert_close(padded[:, :, 0, :2], compact[..., :2])
    torch.testing.assert_close(padded[:, :, 1, :1], compact[..., 2:])
    assert torch.count_nonzero(padded[..., 3]) == 0
    torch.testing.assert_close(output(padded.flatten(-2)), F.linear(compact, output.weight))
    assert values.weight.numel() + output.weight.numel() == 18


def test_global_allocation_pays_the_exact_width_even_with_singular_ties():
    score = torch.tensor([[[6.0, 5.0, 4.0, 2.0], [2.0, 2.0, 1.0, 1.0]]])
    assert allocate(score, 3, "uniform") == [[3, 3]]
    assert allocate(score, 3, "energy") == [[4, 2]]
