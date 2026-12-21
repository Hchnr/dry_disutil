import torch

from scripts.ifeval_upstream_format import tangent_target
from scripts.report_ifeval_upstream_local_bound import relative_rms_bound, rms_adjoint


def test_tangent_target_discards_radial_change_and_inverts_local_norm_scale():
    y = torch.tensor([[2.0, 1.0, 3.0]], dtype=torch.float64)
    weights = torch.tensor([0.8, 1.1, 0.9], dtype=y.dtype)
    desired = torch.tensor([[1.0, -0.5, 0.0]], dtype=y.dtype)
    epsilon = 1e-5
    direction = tangent_target(y, desired, weights, epsilon)
    torch.testing.assert_close((direction * y).sum(), torch.zeros((), dtype=y.dtype), atol=1e-12, rtol=0)

    def norm(z):
        return weights * z * (z.square().mean(dim=1, keepdim=True) + epsilon).rsqrt()

    step = 1e-5
    measured = (norm(y + step * direction) - norm(y)) / step
    unscaled = desired / weights
    projected = unscaled - y * ((unscaled * y).sum() / y.square().sum())
    torch.testing.assert_close(measured, weights * projected, atol=1e-5, rtol=1e-5)


def test_local_bound_uses_the_frobenius_gradient_of_normalized_contrast():
    x = torch.tensor([[1.0, 2.0], [1.0, -3.0]], dtype=torch.float64)
    y = torch.tensor([[2.0, 1.0, 3.0], [2.0, 0.0, 1.0]], dtype=x.dtype)
    target = torch.tensor([[1.0, -0.5, 0.0], [1.0, 0.0, -0.5]], dtype=x.dtype)
    scale = torch.tensor([0.8, 1.1, 0.9], dtype=x.dtype)
    epsilon, energy = 1e-5, 0.0001
    delta = torch.zeros((3, 2), dtype=x.dtype, requires_grad=True)
    shifted = y + x @ delta.T
    normalized = scale * shifted * (shifted.square().mean(dim=1, keepdim=True) + epsilon).rsqrt()
    (gradient,) = torch.autograd.grad((normalized * target).sum(), delta)
    expected = 100 * (1 - (1 - 2 * energy**0.5 * gradient.norm() / target.square().sum()).sqrt())
    actual = relative_rms_bound(target, x, rms_adjoint(y, target, scale, epsilon), energy)
    torch.testing.assert_close(torch.tensor(actual, dtype=x.dtype), expected, atol=1e-12, rtol=0)
