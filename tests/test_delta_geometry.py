from itertools import product

import pytest
import torch

from drydistill.delta_geometry import (
    bf16_mix_geometry,
    fit_diagnostics,
    overlap,
    ridge_correction,
    stochastic_round,
    subspace_round,
)


def test_sign_null_matches_exact_enumeration():
    a = torch.tensor([[1.0, 0.0], [0.0, 3.0], [2.0, 3.0]], dtype=torch.double)
    b = torch.tensor([[1.0, 1.0], [3.0, 4.0], [2.0, 1.0]], dtype=torch.double)
    a = torch.linalg.qr(a).Q
    b = torch.linalg.qr(b).Q
    _, expected = overlap(a, b)
    signed_overlaps = [
        overlap(a, b * torch.tensor(signs, dtype=b.dtype)[:, None])[0]
        for signs in product((-1, 1), repeat=b.shape[0])
    ]
    torch.testing.assert_close(expected, torch.stack(signed_overlaps).mean())


def test_ridge_preserves_disjoint_modes_and_stays_finite_if_they_conflict():
    basis = torch.eye(2, dtype=torch.double)
    a = 2 * basis[:, :1] @ basis[:, :1].T
    b = 4 * basis[:, 1:] @ basis[:, 1:].T
    lam = 0.25
    left, right = ridge_correction(a, b, basis[:, :1], basis[:, 1:], lam)
    torch.testing.assert_close(left @ right.T, (a + b) * (0.5 / (1 + lam)))
    left, right = ridge_correction(a, -a, basis[:, :1], basis[:, :1], lam)
    torch.testing.assert_close(left @ right.T, torch.zeros_like(a))


def test_held_out_replay_excludes_the_fitted_subspace():
    a = torch.diag(torch.tensor([4.0, 1.0, 0.0, 0.0]))
    b = torch.diag(torch.tensor([0.0, 0.0, 8.0, 2.0]))
    u1, s1, vt1 = torch.linalg.svd(a)
    u2, s2, vt2 = torch.linalg.svd(b)
    base = torch.zeros_like(a).to(torch.bfloat16)
    diagnostics = fit_diagnostics(base, a, b, (u1, u2), (s1, s2), (vt1.T, vt2.T), 1, 0.1)
    assert diagnostics["ridge_fit_math"] < diagnostics["mean_fit_math"]
    assert diagnostics["ridge_next_math"] == diagnostics["mean_next_math"]
    assert diagnostics["ridge_next_code"] == diagnostics["mean_next_code"]


def test_average_half_of_one_ulp_can_disappear_or_double_after_bf16_rounding():
    base = torch.tensor([1.0, 1.0 + 2**-7], dtype=torch.bfloat16)
    one_ulp = torch.full((2,), 2**-7)
    result = bf16_mix_geometry(base, one_ulp, torch.zeros_like(one_ulp))
    assert result["math_only_coordinates"] == 2
    assert result["erased_when_one_expert_changed"] == 1
    assert result["single_expert_erasure_rate"] == 0.5
    assert result["single_expert_rounded_mean_energy"] == pytest.approx(
        2 * result["single_expert_mean_energy"]
    )


@pytest.mark.parametrize("ties_only", [False, True])
def test_subspace_round_finds_cancelling_ties_without_raising_weight_error(ties_only):
    target = torch.full((2, 4), 1 + 2**-8)
    basis = torch.full((4, 1), 0.5)
    dtype = torch.bfloat16
    actual, before, after = subspace_round(target, basis, dtype, block=2, sweeps=2, ties_only=ties_only)
    nearest = target.to(dtype)
    assert actual.dtype == dtype
    assert after < before
    torch.testing.assert_close((actual.float() - target) @ basis, torch.zeros((2, 1)))
    torch.testing.assert_close((actual.float() - target).square(), (nearest.float() - target).square())


def test_ties_only_cannot_flip_non_ties():
    target = torch.tensor([[1.0 + 2**-9, 1.0 + 2**-8, 1.0 + 3 * 2**-9]])
    basis = torch.ones((3, 1)) / 3
    dtype = torch.bfloat16
    actual, before, after = subspace_round(target, basis, dtype, ties_only=True)
    assert after <= before
    torch.testing.assert_close(actual[:, [0, 2]], target.to(dtype)[:, [0, 2]])


def test_stochastic_rounds_only_to_adjacent_values_without_systematic_bias():
    high = 1.0 + 2**-7
    target = torch.full((20000,), 1.0 + 2**-9)
    out = stochastic_round(target, torch.bfloat16, torch.Generator().manual_seed(77))
    torch.testing.assert_close(out.unique().float(), torch.tensor([1.0, high]))
    assert (out.float() == high).float().mean().item() == pytest.approx(0.25, abs=0.01)
