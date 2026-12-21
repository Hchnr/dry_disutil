import numpy as np
import torch

from scripts.olmo3_native_margin_fit import Constraints, HeadStep, measure
from scripts.olmo3_batch_rounding_threshold_fit import bf16_grid, rival_max, solve_ball, target_min, threshold
from scripts.olmo3_trajectory_consolidation import solver


def test_native_competition_checks_greedy_ties_and_full_vocabulary():
    logits = torch.tensor([[[1, 17, 17, 2]], [[1, 17, 17, 2]], [[18, 17, 16, 2]]], dtype=torch.bfloat16)
    hidden = torch.ones(3, 1, 2, dtype=torch.bfloat16)
    step = HeadStep(hidden, logits, [0, 1, 2], torch.tensor([[1], [2], [1]]))
    edited = torch.tensor([1, 2])
    observed, moved = measure([step], edited=edited)

    assert moved.tolist() == [[17, 17], [17, 17], [17, 16]]
    assert observed.tolist() == [[17, 17, 2, 1], [17, 17, 1, 1], [17, 18, 0, 0]]
    frames = [solver.Frame(str(i), "guard", 0, desired, hidden[i, 0], torch.from_numpy(moved[i]),
                           0, float(logits[i, 0, 0]), int(observed[i, 3]), 0.0)
              for i, desired in enumerate((1, 2, 1))]
    margins, misses = Constraints(frames, edited).violations(observed)
    np.testing.assert_array_equal(margins, [0, 0, -1])
    np.testing.assert_array_equal(misses, [False, True, True])


def test_bf16_competition_thresholds_follow_native_tie_break():
    grid = bf16_grid()
    assert target_min(grid, 17.0, 0., True) == 17.125
    assert target_min(grid, 17.0, 0., False) == 17.0
    assert rival_max(grid, 17.0, .125, False) == 16.875
    assert rival_max(grid, 17.0, 0., True) == 16.875
    lower = threshold(grid, 17.125, 1, .0005)
    upper = threshold(grid, 16.875, -1, .0005)
    assert torch.tensor(lower).bfloat16().item() == 17.125
    assert torch.tensor(upper).bfloat16().item() == 16.875


def test_bounded_projection_reports_when_linear_intervals_exceed_row_radius():
    settings = {"dual_iterations": 100, "alpha_limit": .02}
    states = np.eye(2)
    active = {(0, 0, 1): .012, (1, 0, -1): .012}
    feasible, fit = solve_ball(states, active, np.array([.02]), settings)
    np.testing.assert_allclose(feasible[0], [.012, -.012], atol=1e-8)
    assert fit["max_primal_residual"] < 1e-8

    clipped, blocked = solve_ball(states, active, np.array([.01]), settings)
    assert np.linalg.norm(clipped[0]) <= .01 + 1e-8
    assert blocked["max_primal_residual"] > .004
