import torch

from scripts.olmo3_masked_probability_qk import (
    dose,
    geometric,
    kl_arrays,
    metric_skew,
    native_logprob,
    rotate_to_dose,
)


def test_skew_descent_uses_actual_weight_radius_and_preserves_rms():
    gen = torch.Generator().manual_seed(774)
    w = torch.randn(3, 6, 11, generator=gen, dtype=torch.float64)
    raw = torch.randn(3, 19, 6, generator=gen, dtype=torch.float64)
    grad = torch.randn(raw.shape, generator=gen, dtype=torch.float64)
    radius = torch.tensor([.0001, .02, .005], dtype=torch.float64)
    skew = metric_skew(w, raw, grad, radius)
    torch.testing.assert_close(skew, -skew.mT)
    torch.testing.assert_close((skew @ w).square().sum(dim=(-2, -1)), radius)
    assert ((raw @ skew.mT) * grad).sum().item() < 0
    rotated = geometric.cayley(skew, 1) @ w
    torch.testing.assert_close(rotated.mT @ rotated, w.mT @ w)


def test_dose_search_keeps_zero_heads_and_matches_physical_bf16_movement():
    gen = torch.Generator().manual_seed(791)
    w = torch.randn(2, 8, 41, generator=gen).bfloat16()
    raw = torch.randn(2, 31, 8, generator=gen)
    grad = torch.randn(raw.shape, generator=gen)
    target = torch.tensor([0.0, 0.064], dtype=torch.float64)
    skew = metric_skew(w, raw, grad, target)
    for side in (1, -1):
        physical, actual, error = rotate_to_dose(w, skew * side, target)
        assert physical.dtype == torch.bfloat16
        torch.testing.assert_close(physical[0], w[0], atol=0, rtol=0)
        torch.testing.assert_close(dose(physical, w), actual)
        torch.testing.assert_close(actual, target, atol=.0005, rtol=.003)
        assert error < 1e-12


def test_true_mask_excludes_future_keys_and_ignored_padding_queries():
    q = torch.tensor([[[[1., 3.]], [[2., 2.]], [[5., 1.]]]], dtype=torch.bfloat16)
    k = q.flip((1,))
    cosine = torch.ones(1, 3, 2, dtype=torch.bfloat16)
    sine = torch.zeros_like(cosine)
    scores, mask = native_logprob(q, k, (cosine, sine), .5)
    assert scores[0, 0, 0, 1].isneginf()
    torch.testing.assert_close(scores.exp().sum(-1), torch.ones(1, 1, 3))
    target = scores.exp().clone()
    target[0, 0, 2] = torch.tensor([1., 0., 0.])
    keep = torch.tensor([[True, True, False]])
    torch.testing.assert_close(kl_arrays(scores, mask, target, keep), torch.zeros(1, dtype=torch.float64),
                               atol=1e-6, rtol=0)
