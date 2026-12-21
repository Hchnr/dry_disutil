import torch

from drydistill.bf16_merge_rounding import resolve_half_ties


def test_directional_ties_preserve_rounding_error_and_match_sham_energy():
    gap = 2**-7
    anchor = torch.tensor([[1 + gap] * 6 + [1] * 4] * 2).float()
    code = torch.tensor([[5, 2, -6, 1, 1, 1, 8, -3, -2, -1]] * 2).float()
    target = anchor + gap / 2
    reliable = torch.tensor([[True], [False]])
    generator = torch.Generator().manual_seed(21)

    even, balanced, sham, eligible, chosen, matched = resolve_half_ties(
        anchor, target, code, reliable, generator
    )

    assert eligible[0].all() and not eligible[1].any()
    assert torch.equal(chosen.sum(dim=1), torch.tensor([1, 0]))
    assert torch.equal(chosen.sum(dim=1), matched.sum(dim=1))
    assert not torch.equal(chosen, matched)
    assert torch.equal((balanced - target).square(), (even - target).square())
    assert torch.equal((sham - target).square(), (even - target).square())
    assert torch.equal((balanced - anchor).square().sum(dim=1), (sham - anchor).square().sum(dim=1))
    even_dot = ((even - anchor) * code).sum(dim=1).abs()
    balanced_dot = ((balanced - anchor) * code).sum(dim=1).abs()
    assert balanced_dot[0] < even_dot[0]
    assert balanced_dot[1] == even_dot[1]


def test_ignores_exactly_representable_and_non_midpoint_targets():
    anchor = torch.ones((1, 3))
    target = anchor + torch.tensor([[0.0, 2**-10, -2**-10]])
    reliable = torch.ones((1, 1), dtype=torch.bool)
    even, balanced, sham, eligible, chosen, matched = resolve_half_ties(
        anchor, target, anchor, reliable, torch.Generator().manual_seed(1)
    )
    assert torch.equal(even, balanced)
    assert torch.equal(even, sham)
    assert not (eligible | chosen | matched).any()
