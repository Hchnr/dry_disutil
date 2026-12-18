"""Check the post-hoc random-deletion comparison without any model data."""

import itertools
import importlib.util
from pathlib import Path

import torch

location = Path(__file__).resolve().parents[1] / "scripts" / "single_drift.py"
spec = importlib.util.spec_from_file_location("single_drift", location)
drift = importlib.util.module_from_spec(spec)
spec.loader.exec_module(drift)


def test_uniform_drop_expectation_matches_enumeration():
    generator = torch.Generator().manual_seed(443)
    h = torch.randn((4, 7), dtype=torch.float64, generator=generator)
    d = torch.randn((3, 7), dtype=torch.float64, generator=generator)
    for count in (0, 1, 3, 6, 7):
        errors = [
            (h[:, ix] @ d[:, ix].T).square().sum() for ix in itertools.combinations(range(7), count)
        ]
        torch.testing.assert_close(
            drift.uniform_drop_expectation(h, d, count), torch.stack(errors).mean()
        )


def test_first_token_concentration():
    x = torch.ones((32, 512))
    x[:, 0] = 511
    summary = drift.extremes(x.flatten(), 512, "energy")
    assert summary["energy_top32_first_count"] == 32
    assert summary["energy_first_token_share"] == 0.5
    assert summary["energy_max_doc_share"] == 1 / 32
