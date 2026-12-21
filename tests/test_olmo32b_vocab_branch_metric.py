import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from olmo32b_vocab_branch_metric import FoldedInput, tangent_coefficients


def test_rank_two_fit_agrees_with_explicit_first_branch_jacobian():
    g = torch.Generator().manual_seed(42)

    def normal(*size):
        return torch.randn(*size, generator=g)

    rows, targets, basis, vo = normal(5, 4), normal(5, 4), normal(3, 4), normal(4, 4)
    gains = normal(4).square() + 0.1
    eye = torch.eye(4)
    diag = gains.diag()
    scale = 0.4
    eps = 1e-3
    fixed = eye + scale * vo.T @ diag @ vo
    constant, local, _ = tangent_coefficients(rows, targets, basis, fixed, vo, gains, scale, eps)

    for i, (row, target) in enumerate(zip(rows, targets, strict=True)):
        out = vo @ row
        unit = out / (out.square().sum() + 4 * eps).sqrt()
        tangent = eye - torch.outer(unit, unit)
        metric = eye + scale * vo.T @ tangent @ diag @ tangent @ vo
        expected_constant = torch.linalg.solve(basis @ fixed @ basis.T, basis @ fixed @ target)
        expected_local = torch.linalg.solve(basis @ metric @ basis.T, basis @ metric @ target)
        torch.testing.assert_close(constant[i], expected_constant, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(local[i], expected_local, atol=1e-5, rtol=1e-5)


def test_factor_embedding_preserves_logical_exact_and_tail_ids():
    bf16 = torch.bfloat16
    make = torch.nn.Parameter
    exact = make(torch.tensor([[1, 2], [3, 4]], dtype=bf16), requires_grad=False)
    basis = make(torch.tensor([[2, 1]], dtype=bf16), requires_grad=False)
    coef = make(torch.tensor([[2]], dtype=bf16), requires_grad=False)
    gain = make(torch.tensor([0.5], dtype=bf16), requires_grad=False)
    module = FoldedInput(exact, basis, coef, torch.tensor([1, 2, 0]), torch.tensor([1]), gain)
    expected = torch.tensor([[[1, 2], [5.5, 4], [3, 4]]], dtype=bf16)
    assert module(torch.tensor([[2, 1, 0]])).equal(expected)
