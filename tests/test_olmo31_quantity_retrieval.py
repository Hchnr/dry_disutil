import types

import torch
from transformers.models.olmo3.modeling_olmo3 import Olmo3RMSNorm

from scripts.audit_olmo31_quantity_trust_region import constrained_fit
from scripts.fit_olmo31_quantity_bounded_residual import shell_preimage
from scripts.olmo31_quantity_retrieval_probe import fact_direction, rotary


def test_fact_gradient_matches_tangent_direction_after_rope_and_shared_rms():
    generator = torch.Generator().manual_seed(1728)
    batch, length, heads, dim = 2, 3, 2, 4
    query = torch.randn((batch, heads * dim), generator=generator, requires_grad=True)
    key = torch.randn((batch, length, heads * dim), generator=generator)
    phase = torch.randn((batch, length, dim // 2), generator=generator).repeat(1, 1, 2)
    cosine, sine = phase.cos(), phase.sin()
    module = types.SimpleNamespace(head_dim=dim, scaling=dim ** -.5, q_norm=Olmo3RMSNorm(heads * dim))
    with torch.no_grad():
        module.q_norm.weight.copy_(torch.linspace(.35, .88, heads * dim))
    rows = [{"positions": {"base": [0], "net": [1]}} for _ in range(batch)]
    args = {"raw": query.detach(), "x": query.detach(), "rope": (cosine, sine), "k": key}
    measurement = fact_direction(module, args, rows, [0] * batch)
    query_view = query.view(batch, heads, dim)
    q_emb = rotary(module.q_norm(query).view(batch, heads, dim), cosine[:, None, -1], sine[:, None, -1])
    k_emb = rotary(key.view(batch, length, heads, dim).transpose(1, 2), cosine[:, None], sine[:, None])
    gap = (q_emb * (k_emb[:, :, 0] - k_emb[:, :, 1])).sum(-1) * module.scaling
    grad, = torch.autograd.grad(gap.sum(), query)
    grad = grad.view(batch, heads, dim)
    grad -= (grad * query_view).sum(-1, keepdim=True) * query_view / query_view.square().sum(-1, keepdim=True)
    torch.testing.assert_close(measurement["gap"], gap)
    torch.testing.assert_close(measurement["signed_key_grad"], grad)


def normalized(raw, gain, eps):
    value = raw.float()
    return value * gain * torch.rsqrt(value.square().mean(-1, keepdim=True) + eps)


def test_shell_fit_keeps_useful_response_when_a_gain_is_nearly_zero():
    eps = 1e-6
    raw = torch.tensor([[.7, -.5, .8, .1]], dtype=torch.bfloat16)
    gain = torch.tensor([1., .4, .2, 1e-6])
    desired = torch.tensor([[.25, .3, .1, 8.]])
    goal = normalized(raw, gain, eps) + desired
    predicted, report = shell_preimage(raw, gain, desired, eps)
    naive = normalized(goal / gain, gain, eps)
    achieved = normalized(predicted, gain, eps)
    assert report["shell_active"] == 1
    assert torch.isfinite(predicted).all()
    assert (achieved[:, :3] - goal[:, :3]).norm() < (naive[:, :3] - goal[:, :3]).norm() / 8
    torch.testing.assert_close(predicted.float().norm(), raw.float().norm(), rtol=.003, atol=0)


def test_trust_region_assigns_same_matrix_budget_across_unbalanced_modes():
    features = torch.diag(torch.tensor([1., 10.]))
    targets = torch.eye(2) * 8
    unrestricted = torch.linalg.solve(features, targets).T
    clipped = unrestricted / unrestricted.norm()
    optimum, diagnostics = constrained_fit(features, targets, budget=1.)
    assert diagnostics["dual_multiplier"] > 0
    torch.testing.assert_close(optimum.norm(), torch.tensor(1.), rtol=1e-6, atol=0)
    assert (features @ optimum.T - targets).norm() < (features @ clipped.T - targets).norm() - 2
