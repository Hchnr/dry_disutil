import torch

from scripts.ifeval_swiglu_depth import robust_minimum_margin


def test_swiglu_depth_reserves_more_margin_for_originally_losing_tokens():
    original = torch.tensor([-10.0, -2.0, 0.0, 3.0])
    required = robust_minimum_margin(original, 0.5, 0.45)
    torch.testing.assert_close(required, torch.tensor([5.0, 1.4, 0.5, 0.5]))
