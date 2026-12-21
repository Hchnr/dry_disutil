import torch

from scripts.ifeval_layer_channel_graft import channel_effects, graft


def test_signed_channel_effects_sum_to_the_full_donor_residual():
    base_state = torch.tensor([[2.0, 3.0, -2.0], [-3.0, 1.0, 2.0]]).bfloat16()
    donor_state = torch.tensor([[1.0, 4.0, -3.0], [2.0, 1.0, -1.0]]).bfloat16()
    base_down = torch.tensor([[1.0, 2.0, 3.0], [4.0, 2.0, 3.0]]).bfloat16()
    donor_down = torch.tensor([[1.0, -2.0, 3.0], [6.0, 2.0, -1.0]]).bfloat16()
    per_channel = (
        donor_state.float()[:, None, :] * donor_down.float()
        - base_state.float()[:, None, :] * base_down.float()
    )
    full = per_channel.sum(-1)
    expected_signed = (per_channel * full[:, :, None]).sum(1).mean(0) / full.square().sum(1).mean()
    signed, energy = channel_effects(base_state, donor_state, base_down, donor_down)
    torch.testing.assert_close(signed, expected_signed)
    torch.testing.assert_close(energy, per_channel.square().sum(1).mean(0))
    torch.testing.assert_close(signed.sum(), torch.tensor(1.0))


def test_graft_uses_matching_gate_up_rows_and_down_columns():
    base = (torch.zeros((3, 2)), torch.ones((3, 2)), torch.full((2, 3), 2.0))
    donor = tuple(weight + 3 for weight in base)
    first, second, last = graft(base, donor, [1])
    torch.testing.assert_close(first, torch.tensor([[0.0, 0.0], [3.0, 3.0], [0.0, 0.0]]))
    torch.testing.assert_close(second, torch.tensor([[1.0, 1.0], [4.0, 4.0], [1.0, 1.0]]))
    torch.testing.assert_close(last, torch.tensor([[2.0, 5.0, 2.0], [2.0, 5.0, 2.0]]))
    assert all(torch.all(original == index) for index, original in enumerate(base))
