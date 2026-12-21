import itertools
import runpy
from pathlib import Path

import torch

runner = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/olmo_weight_scaling.py"))


def test_edge_protection_preserves_exact_parameter_budget():
    widths = runner["protected_widths"](32, 11008, 10624)
    assert widths[:2] == widths[-2:] == [11008, 11008]
    assert max(widths[2:-2]) - min(widths[2:-2]) == 64
    assert sum(widths) == 32 * 10624
    assert all(w % 64 == 0 for w in widths)


def test_aligned_relative_allocation_matches_exhaustive_optimum():
    scores = torch.tensor([
        [1.0, 3, 3, 4, 5, 9, 10, 13],
        [0.2, 0.4, 0.8, 3, 5, 9, 12, 14],
        [0.8, 0.9, 2, 2, 2, 2, 2, 2],
    ])
    widths = runner["relative_energy_widths"](scores, target=6, alignment=2)

    def objective(candidate):
        return sum(float(row[: 8 - w].sum() / row.sum()) for row, w in zip(scores, candidate, strict=True))

    alternatives = [x for x in itertools.product((4, 6, 8), repeat=3) if sum(x) == 18]
    assert sum(widths) == 18
    assert widths == [6, 4, 8]
    assert objective(widths) == min(map(objective, alternatives))


def test_tied_relative_costs_keep_layer_prefix():
    scores = torch.ones(4, 8)
    assert runner["relative_energy_widths"](scores, target=6, alignment=2) == [4, 4, 8, 8]
