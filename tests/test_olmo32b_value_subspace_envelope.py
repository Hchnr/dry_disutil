from itertools import pairwise
from pathlib import Path

import torch


def test_head_specific_decoder_and_envelope_match_dense_regression(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from olmo32b_group_value_subspace_envelope import RIDGE, make_solver, optimize

    rng = torch.Generator().manual_seed(11)
    heads, width, rank, hidden = 3, 5, 3, 12
    x = torch.randn(30, heads * width, dtype=torch.float64, generator=rng)
    output = torch.randn(heads, hidden, width, dtype=x.dtype, generator=rng)
    gain = torch.rand(hidden, dtype=x.dtype, generator=rng) + 0.7
    original = output.transpose(1, 2).reshape(heads * width, hidden)
    y = x @ original
    weighted = original * gain
    covariance = x.mT @ x
    metric = weighted @ weighted.mT
    q = torch.linalg.qr(torch.randn(width, rank, dtype=x.dtype, generator=rng)).Q.requires_grad_()
    solver = make_solver(covariance, metric, heads)
    coeff, loss, _, tangent = solver(q, gradient=True)

    bank = torch.block_diag(*([q] * heads))
    z = x @ bank
    ridge = RIDGE * covariance.diagonal().mean()
    eye = torch.eye(heads * rank, dtype=x.dtype)
    initial = bank.mT @ original
    expected = torch.linalg.solve(z.mT @ z + ridge * eye, z.mT @ y + ridge * initial)
    torch.testing.assert_close(coeff @ original, expected)
    objective = ((z @ expected - y) * gain).square().sum() + ridge * ((expected - initial) * gain).square().sum()
    gradient = torch.autograd.grad(objective, q)[0]
    torch.testing.assert_close(loss, objective)
    torch.testing.assert_close(tangent, gradient - q @ (q.mT @ gradient))

    _, result = optimize(covariance, output, gain, q.detach().T)
    steps = result["objective_after_each_step"]
    assert all(a >= b for a, b in pairwise(steps))
    assert steps[-1] < steps[0]
