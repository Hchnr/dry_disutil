import pytest
import torch

from drydistill.rms_residual_ray import last_branch_pair, last_branch_target, max_ray_blend


def norm_branch(x, gain, eps):
    return gain * x / (x.square().mean() + eps).sqrt()


def test_minimal_root_keeps_the_original_branch_when_already_on_target():
    r = torch.tensor([3., 0.], dtype=torch.float64)
    w = torch.tensor([1., 0.], dtype=torch.float64)
    gain = torch.tensor([2., 1.], dtype=torch.float64)
    answer = last_branch_target(r, w, gain, torch.tensor([1., 0.]), 1.)
    assert torch.allclose(answer, w)


def test_reachable_donor_preserves_radial_scale_and_direction():
    r = torch.tensor([2., 0.], dtype=torch.float64)
    w = torch.tensor([0., 1.], dtype=torch.float64)
    gain = torch.ones_like(r)
    target = torch.tensor([1., .1], dtype=torch.float64)
    f, y = max_ray_blend(r, w, gain, target, 1.)
    assert f == 1.
    assert y.norm() == pytest.approx(float(w.norm()), rel=1e-10)
    assert torch.nn.functional.cosine_similarity(r + norm_branch(y, gain, 1.), target, dim=0) == pytest.approx(1.)


def test_unreachable_ray_returns_an_interior_reachable_fraction():
    r = torch.tensor([2., 0.], dtype=torch.float64)
    w = torch.tensor([0., 1.], dtype=torch.float64)
    gain = torch.ones_like(r)
    goal = torch.tensor([0., 1.], dtype=torch.float64)
    assert last_branch_target(r, w, gain, goal, 1.) is None
    f, y = max_ray_blend(r, w, gain, goal, 1.)
    assert 0. < f < 1.
    assert y.norm() == pytest.approx(float(w.norm()), rel=1e-10)
    baseline = torch.nn.functional.normalize(r + norm_branch(w, gain, 1.), dim=0)
    answer_direction = (1. - f) * baseline + f * goal
    assert torch.nn.functional.cosine_similarity(r + norm_branch(y, gain, 1.), answer_direction,
                                                dim=0) == pytest.approx(1.)


def test_pair_preference_can_be_reached_without_copying_the_direction():
    r = torch.tensor([0., 2.], dtype=torch.float64)
    w = torch.tensor([0., 1.], dtype=torch.float64)
    gain = torch.ones_like(r)
    difference = torch.tensor([1., -.2], dtype=torch.float64)
    old_skip = r + norm_branch(w, gain, 1.)
    projection = last_branch_pair(r, w, gain, gain, difference, 1., .1)
    assert old_skip.dot(difference) < 0.
    assert projection.norm() == pytest.approx(float(w.norm()))
    assert (r + norm_branch(projection, gain, 1.)).dot(difference) == pytest.approx(
        float(.1 * (old_skip.square().mean() + 1.).sqrt())
    )
    assert last_branch_pair(torch.tensor([-10., 0.]), w, gain, gain, torch.tensor([1., 0.]), 1., .1) is None
