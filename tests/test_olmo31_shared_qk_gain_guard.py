import pytest
import torch

from scripts.fit_olmo31_shared_qk_gain_guard import exact_factors


def test_shared_qk_gain_guard_changes_only_original_gain_slots():
    config = {"hidden_size": 128, "num_attention_heads": 8}
    state = {"0.basis": torch.ones(1, 128, dtype=torch.bfloat16)}
    for side in ("q", "k"):
        state[f"0.{side}.rows"] = torch.tensor([0, 63, 64])
        state[f"0.{side}.gains"] = torch.tensor([2., -1., .5], dtype=torch.bfloat16)
        state[f"0.{side}.coefficients"] = torch.ones(3, 1, dtype=torch.bfloat16)

    physical, modified, retained = exact_factors(state, config, torch.tensor([[.5, .25]]))

    assert modified == 6
    assert retained == pytest.approx((1 + .5**2 + .125**2) / (2**2 + 1 + .5**2))
    for name, value in state.items():
        if name.endswith(".gains"):
            torch.testing.assert_close(physical[name], torch.tensor([1., -.5, .125], dtype=torch.bfloat16))
        else:
            assert physical[name] is value
