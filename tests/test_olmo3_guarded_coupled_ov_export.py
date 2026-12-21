import torch

from scripts.audit_olmo3_coupled_ov_head_guard import guard, squared_distance
from scripts.olmo3_guarded_coupled_ov_export import matched_boundary


def test_partial_boundary_rounding_matches_tied_bf16_steps():
    plain = (torch.ones(2, 4, 4), torch.ones(2, 4, 4))
    ulp = 2 ** -7
    gauge = tuple(x + ulp for x in plain)
    radius = torch.tensor([5, 11], dtype=torch.float64) * ulp ** 2
    _, scalar_o, scalar_v = guard(gauge, plain, radius)
    assert torch.equal(squared_distance(scalar_o, scalar_v, *plain), torch.zeros(2, dtype=torch.float64))
    actual_o, actual_v = matched_boundary(gauge, plain, radius, seed=146)
    assert torch.equal(squared_distance(actual_o, actual_v, *plain), radius)
    repeated = matched_boundary(gauge, plain, radius, seed=146)
    torch.testing.assert_close(actual_o, repeated[0], atol=0, rtol=0)
    torch.testing.assert_close(actual_v, repeated[1], atol=0, rtol=0)
