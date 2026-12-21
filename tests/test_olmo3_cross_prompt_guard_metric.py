import torch

from scripts.fit_olmo3_cross_prompt_action_transfer import guard_factor


def test_guard_factor_weights_programs_equally_and_keeps_native_margins():
    h = torch.tensor([[1., 0.], [1., 1.], [1., 1.]], dtype=torch.float64)
    factor = guard_factor(h, ["first", "second", "second"], 4.)
    deduplicated = guard_factor(h[:2], ["first", "second"], 4.)

    torch.testing.assert_close(factor, deduplicated)
    torch.testing.assert_close(factor @ factor.T, torch.tensor([[4., 1.], [1., 2.]], dtype=h.dtype))

    replacement = torch.tensor([[2.], [-3.]], dtype=h.dtype)
    transformed_features = torch.linalg.solve_triangular(factor, h.T, upper=False).T
    native_delta = torch.linalg.solve_triangular(factor.T, replacement, upper=True)
    torch.testing.assert_close(transformed_features @ replacement, h @ native_delta)
