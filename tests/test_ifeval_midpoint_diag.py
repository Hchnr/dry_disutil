import torch

from scripts.ifeval_midpoint_diag import midpoint


def test_strict_midpoint_only_adds_energy_and_distinguishes_erased_updates():
    dtype = torch.bfloat16
    base = torch.tensor([1, 1, 1, -1, 1], dtype=dtype)
    code = torch.tensor([1.0078125, 1.0078125, 1.015625, -1.0078125, 1.0078125], dtype=dtype)
    instruction = torch.tensor([1, 1.015625, 1.0234375, -1, 0.9921875], dtype=dtype)
    target, nearest, step, _, gain, tied, upward, erased = midpoint(code, instruction, base)
    assert tied.tolist() == [True, True, True, True, False]
    assert upward.tolist() == [True, False, True, True, False]
    assert erased.tolist() == [True, False, False, True, False]
    chosen = nearest + upward * step
    torch.testing.assert_close((chosen - target).square(), (nearest - target).square(), atol=0, rtol=0)
    assert bool(gain[upward].gt(0).all())
