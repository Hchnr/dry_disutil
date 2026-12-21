import pytest
import torch

from drydistill.rms_pair_rows import last_pair_on_rows, shared_rows


def test_restricted_edit_preserves_other_coordinates_and_branch_norm():
    raw = torch.tensor([0., 3., 4.], dtype=torch.float64)
    gain = torch.ones_like(raw)
    skip = torch.zeros_like(raw)
    pair = torch.tensor([1., 0., 0.], dtype=raw.dtype)
    rows = torch.tensor([0, 1])
    epsilon = .1
    margin = .4

    updated = last_pair_on_rows(skip, raw, gain, gain, pair, epsilon, margin, rows)
    rms = (raw.square().mean() + epsilon).sqrt()
    final_rms = ((raw / rms).square().mean() + epsilon).sqrt()

    assert torch.equal(updated[2:], raw[2:])
    assert updated.norm().item() == pytest.approx(raw.norm().item())
    assert ((updated / rms).dot(pair) / final_rms).item() == pytest.approx(margin)
    assert last_pair_on_rows(skip, raw, gain, gain, pair, epsilon, 10., rows) is None


def test_shared_rows_prefers_pair_direction_after_removing_radial_component():
    raw = torch.tensor([[10., 0., 0.], [10., 0., 0.]])
    gain = torch.ones(3)
    pairs = torch.tensor([[20., 0., .5], [30., 1., .5]])

    assert shared_rows(raw, gain, gain, pairs, 1).tolist() == [2]
