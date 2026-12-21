import torch

from scripts.ifeval_output_layer_rope import directions, match_bf16_energy


def test_budget_matching_between_two_bf16_rounding_steps():
    anchor = torch.ones(8)
    update = torch.full_like(anchor, 2 / 128)
    target = 3 / 128**2
    rounded, details = match_bf16_energy(anchor, update, torch.bfloat16, 0.5, target, 22, seed=7)
    assert abs(details["low_scale"] - 0.25) < 1e-5
    assert abs(details["high_scale"] - 0.25) < 1e-5
    assert details["boundary_changes"] == 3
    assert float((rounded.float() - anchor).square().sum()) == target


def test_private_and_counterpoint_use_opposed_output_subspaces():
    code = torch.diag(torch.tensor([4.0, 1.0, 0.0]))
    delta = torch.diag(torch.tensor([2.0, 3.0, 0.5]))
    (_, private, counter), protected = directions(code, code + delta, torch.zeros_like(code), 1, 2, 2)
    torch.testing.assert_close(protected.T @ private, torch.zeros(1, 3), atol=1e-6, rtol=0)
    torch.testing.assert_close(counter, protected @ (protected.T @ delta), atol=1e-6, rtol=0)
    torch.testing.assert_close(private.norm(), torch.tensor(3.0), atol=1e-6, rtol=0)
