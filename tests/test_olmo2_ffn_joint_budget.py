import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from olmo2_ffn_joint_budget import greedy_append


def test_greedy_joint_update_includes_signed_interactions_with_all_previous_removals():
    kernel = torch.tensor([
        [2.0, -0.6, 0.4, 0.2],
        [-0.6, 1.3, -0.2, 0.8],
        [0.4, -0.2, 0.9, 0.0],
        [0.2, 0.8, 0.0, 1.0],
    ])
    selected = greedy_append(kernel, anchor=1, count=2)
    expected = [0]
    for index in selected.tolist():
        remaining = set(range(len(kernel))) - set(expected)
        brute = min(remaining, key=lambda k: float(kernel[expected + [k]][:, expected + [k]].sum()))
        assert index == brute
        expected.append(index)
    assert expected == [0, 1, 2]
