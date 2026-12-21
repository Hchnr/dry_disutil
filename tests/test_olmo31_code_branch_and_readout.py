import torch
from torch.nn import functional as F

from scripts.audit_olmo31_compact_code_forks import first_difference
from scripts.eval_olmo31_guarded_code_readout import residual_factors


def test_shared_prefix_ending_is_not_a_pair_of_distinct_emitted_tokens():
    assert first_difference([4, 7, 11], [4, 7, 13]) == 2
    assert first_difference([4, 7], [4, 7, 13]) is None
    assert first_difference([4, 7], [4, 7]) is None


def test_folded_readout_reduces_code_state_error_and_preserves_math_span_in_float():
    rng = torch.Generator().manual_seed(17)
    anchor = torch.randn(48, 20, generator=rng)
    math = torch.cat((torch.eye(20)[:4], torch.eye(20)[1:2]))
    targets = anchor + anchor[:, 5:6] * torch.randn(1, 20, generator=rng)
    input_factor, output_factor, guard = residual_factors(anchor, targets, math)
    assert len(guard) == 4
    corrected = anchor + anchor @ input_factor @ output_factor
    assert torch.dist(corrected, targets) < torch.dist(anchor, targets)

    head = torch.randn(32, 20, generator=rng)
    folded = head + (head @ output_factor.T) @ input_factor.T
    torch.testing.assert_close(F.linear(anchor, folded), F.linear(corrected, head), atol=5e-5, rtol=1e-5)
    torch.testing.assert_close(F.linear(math, folded), F.linear(math, head), atol=1e-5, rtol=1e-5)
