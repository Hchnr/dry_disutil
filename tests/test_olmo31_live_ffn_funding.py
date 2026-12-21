import torch

from scripts.export_olmo31_live_ffn_funding import choose_swaps, rms_channel_energy


def test_rms_channel_proxy_matches_the_operator_jvp():
    rng = torch.Generator().manual_seed(2)
    dims, channels = 6, 4
    x = torch.randn((3, dims), generator=rng)
    down = torch.randn((dims, channels), generator=rng)
    a = torch.randn((3, channels), generator=rng)
    gain = torch.randn(dims, generator=rng)
    eps = 1e-5

    def norm(y):
        return gain * y * (y.square().mean(-1, keepdim=True) + eps).rsqrt()

    expected = []
    for i in range(channels):
        _, response = torch.func.jvp(norm, (x,), (a[:, i, None] * down[:, i],))
        expected.append(response.square().sum(-1))
    torch.testing.assert_close(rms_channel_energy(a, x, down, gain, eps), torch.stack(expected, dim=1))


def test_swap_retains_width_and_respects_both_domains():
    code = torch.tensor([9, 8, 5, 9, 1, 2, 9, 1], dtype=torch.float64).expand(3, -1)
    math = torch.tensor([8, 1, 5, 9, 2, 3, 9, 9], dtype=torch.float64).expand(3, -1)
    before = torch.tensor([0, 1, 2])
    scope = {"low_cost_kept_shortlist": 5, "code_weight": .65, "math_weight": .35,
             "max_negative_phase_benefit_fraction_per_swap": .01,
             "max_replacements_per_layer": 2, "slots_per_layer": 3}
    swaps, after = choose_swaps(code, math, before, scope)
    assert len(after) == len(before)
    assert len(swaps) == scope["max_replacements_per_layer"]
    assert 1 in after and 7 not in after
    assert (code[:, after].sum(-1) < code[:, before].sum(-1)).all()
    assert (math[:, after].sum(-1) < math[:, before].sum(-1)).all()
