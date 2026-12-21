import torch

from scripts import olmo3_rope_rms_preserving_fusion as fusion


def test_rotations_preserve_full_input_rms_form_and_matched_weight_dose():
    rng = torch.Generator().manual_seed(41)
    original = torch.randn((5, 2, 9), generator=rng, dtype=torch.float64)
    theta = torch.randn(5, generator=rng, dtype=torch.float64) / 30
    plus = fusion.rotate(original, theta)
    minus = fusion.rotate(original, -theta)
    flat = lambda x: x.reshape(-1, x.shape[-1])

    torch.testing.assert_close(flat(plus).T @ flat(plus), flat(original).T @ flat(original),
                               rtol=1e-13, atol=1e-13)
    torch.testing.assert_close((plus - original).square().sum((1, 2)), (minus - original).square().sum((1, 2)),
                               rtol=1e-13, atol=1e-13)


def test_grid_projection_agrees_with_explicit_complex_kernels():
    rng = torch.Generator().manual_seed(9)
    dtype = torch.float64
    q = torch.randn((4, 2, 5), generator=rng, dtype=dtype)
    k = torch.randn((4, 2, 5), generator=rng, dtype=dtype)
    q_gain = torch.rand((4, 2), generator=rng, dtype=dtype)
    k_gain = torch.rand((4, 2), generator=rng, dtype=dtype)
    one = torch.ones((), dtype=dtype)
    grid = fusion.make_grid("cpu", dtype)
    q0, k0, q1, k1 = [torch.complex(torch.randn(4, 5, generator=rng, dtype=dtype),
                                    torch.randn(4, 5, generator=rng, dtype=dtype)) for _ in range(4)]
    endpoints = ((.25, q0, k0), (.75, q1, k1))
    reference = .25 * q0.unsqueeze(2) * k0.conj().unsqueeze(1) + .75 * q1.unsqueeze(2) * k1.conj().unsqueeze(1)

    measured = fusion.project(fusion.rotation_basis(q, q_gain, one), fusion.rotation_basis(k, k_gain, one),
                              endpoints, grid)
    losses = []
    for angle in grid[0]:
        l = fusion.effective(fusion.rotate(q, angle[0].expand(4)), q_gain, one)
        r = fusion.effective(fusion.rotate(k, angle[1].expand(4)), k_gain, one)
        losses.append((l.unsqueeze(2) * r.conj().unsqueeze(1) - reference).abs().square().sum((1, 2)))
    indices = torch.stack(losses).argmin(0)
    torch.testing.assert_close(measured, grid[0][indices], rtol=0, atol=0)


def test_head_weight_variation_matches_complex_residual_derivatives():
    from scripts import olmo3_head_orthogonal_qk_fusion as head

    rng = torch.Generator().manual_seed(116)

    def complex_sample():
        return torch.complex(torch.randn((3, 5), generator=rng, dtype=torch.float64),
                             torch.randn((3, 5), generator=rng, dtype=torch.float64))

    q, k = [complex_sample().requires_grad_() for _ in range(2)]
    targets = [(.25, complex_sample(), complex_sample()), (.75, complex_sample(), complex_sample())]
    value = -.5 * fusion.error(q, k, targets).sum()
    gradients = torch.autograd.grad(value, (q, k))
    for side, expected in enumerate(gradients):
        torch.testing.assert_close(head.variation((q, k), targets, side), expected, rtol=1e-12, atol=1e-12)


def test_cayley_inverse_preserves_a_full_head_quadratic_form():
    from scripts import olmo3_head_orthogonal_qk_fusion as head

    rng = torch.Generator().manual_seed(69)
    a = torch.randn((3, 8, 8), generator=rng, dtype=torch.float64)
    skew = a - a.mT
    matrices = torch.randn((3, 8, 9), generator=rng, dtype=torch.float64)
    rotation = head.cayley(skew, .03125)
    inverse = head.cayley(skew, -.03125)
    plus, minus = rotation @ matrices, inverse @ matrices
    torch.testing.assert_close(inverse, rotation.mT, rtol=0., atol=1e-13)
    torch.testing.assert_close(plus.mT @ plus, matrices.mT @ matrices, rtol=1e-13, atol=1e-13)
    torch.testing.assert_close((plus - matrices).norm(dim=(1, 2)), (minus - matrices).norm(dim=(1, 2)),
                               rtol=1e-13, atol=1e-13)
