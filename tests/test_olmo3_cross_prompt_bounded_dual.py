import numpy as np
import pytest
import torch

from scripts.fit_olmo3_cross_prompt_radius_audit import bounded_dual


def test_radius_constraint_moves_work_to_the_other_readout_row():
    states = np.array([[1.0, 0.0]])
    scores = np.zeros((1, 3))
    radii = np.array([0.2, 0.5])

    delta = bounded_dual({(0, 0, 1): 0.5}, states, scores, 2, radii)

    torch.testing.assert_close(delta, torch.tensor([[0.2, 0.0], [-0.3, 0.0]]))


def test_radius_constraint_detects_insufficient_total_row_capacity():
    with pytest.raises(ValueError, match="separating certificate"):
        bounded_dual({(0, 0, 1): 0.8}, np.array([[1.0, 0.0]]), np.zeros((1, 3)), 2, np.array([0.2, 0.5]))
