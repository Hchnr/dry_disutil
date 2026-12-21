import torch

from scripts.olmo32b_ffn_joint_branch_budget import branch_gram, swap_masks


def test_pairwise_gram_matches_direct_jacobian_even_with_rms_cross_terms():
    random = torch.Generator().manual_seed(21)
    y = torch.randn((5, 7), generator=random, dtype=torch.float64)
    a = torch.randn((5, 4), generator=random, dtype=torch.float64)
    w = torch.randn((7, 4), generator=random, dtype=torch.float64)
    gain = torch.randn((7,), generator=random, dtype=torch.float64)
    eps = 1e-5
    measured = branch_gram(a, y, w, gain, eps)
    perturbations = []
    for row, values in zip(y, a, strict=True):
        tangent = torch.autograd.functional.jacobian(lambda z: z * (z.square().mean() + eps).rsqrt() * gain, row)
        perturbations.append(tangent @ w * values)
    stack = torch.cat(perturbations, dim=0)
    torch.testing.assert_close(measured, stack.T @ stack, rtol=1e-10, atol=1e-10)


def test_joint_mask_swap_uses_cancellation_while_preserving_width():
    features = torch.tensor([[1.0, 1.0, -0.9], [0.0, 0.1, 0.0]])
    h = (features.T @ features).unsqueeze(0)
    previous = torch.tensor([True, True, False])
    next_mask, history = swap_masks(h, previous, 1)
    assert next_mask.tolist() == [True, False, True]
    assert len(history) == 2 and history[-1] < history[0]
