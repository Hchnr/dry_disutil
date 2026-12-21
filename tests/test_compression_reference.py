import hashlib
from fractions import Fraction

import torch

from scripts import activation_pruning_baseline, ffn_width_budgets, prepare_pg19


def test_activation_energy_ranking_survives_reciprocal_channel_scaling():
    hidden = torch.tensor([[1.0, 3.0, 2.0], [1.0, 3.0, 2.0]])
    down = torch.tensor([[5.0, 1.0, 2.0], [0.0, 0.0, 0.0]])
    scale = torch.tensor([0.5, 5.0, 10.0])
    keep = activation_pruning_baseline.activation_keep(hidden, down, 2)
    torch.testing.assert_close(keep, torch.tensor([0, 2]))
    torch.testing.assert_close(
        activation_pruning_baseline.activation_keep(hidden * scale, down / scale, 2), keep
    )


def test_pg19_excerpt_is_reproducible_and_avoids_boundary(monkeypatch):
    original = "abcdé" * 2500
    raw = original.encode()
    monkeypatch.setattr(prepare_pg19, "download", lambda _: raw)
    sample, provenance = prepare_pg19.excerpt("validation/42.txt", 8192)
    offset = provenance["character_offset"]
    assert sample["id"] == "pg19-validation-42"
    assert 2048 <= offset <= len(original) - 8192 - 2048
    assert sample["text"] == original[offset : offset + 8192]
    assert provenance["sha256"] == hashlib.sha256(raw).hexdigest()
    assert (sample, provenance) == prepare_pg19.excerpt("validation/42.txt", 8192)


def test_aligned_variable_budget_can_stay_closer_to_parameter_target():
    result = ffn_width_budgets.budgets(1536, 8960, 28, 1_543_714_304, 256, Fraction(1, 20))
    assert result["uniform_nearest"]["mean_ffn_width"] == 8448
    assert result["uniform_at_least"]["mean_ffn_width"] == 8192
    assert result["uniform_nearest"]["removed_fraction"] < 0.05
    assert result["variable_at_least"]["total_ffn_width"] == 233_984
    assert result["variable_at_least"]["student_parameters"] == 1_465_857_536
