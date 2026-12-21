import torch

from drydistill.bf16_rounding_guard import quota_preserving_swaps


def test_same_step_swaps_reduce_each_response_and_keep_signed_dose():
    steps = torch.tensor([[1., 1., -2., -2.]])
    active = torch.tensor([[True, False, True, False]])
    inputs = torch.eye(4)
    errors = torch.tensor([[4., 0., -4., 0.], [2., 0., -3., 0.]])
    cohorts = tuple((inputs, e[None, :]) for e in errors)
    changed = quota_preserving_swaps(steps, active, cohorts, seed=3, block_width=4, sweeps=2)
    assert torch.equal(changed, ~active)
    assert torch.equal((steps * active).sort(1).values, (steps * changed).sort(1).values)
    delta = steps * changed - steps * active
    assert ((errors + delta @ inputs.T).square().sum(1) < errors.square().sum(1)).all()


def test_wrong_signed_step_or_conflicting_cohort_blocks_swap():
    steps = torch.tensor([[1., 1., -2., 4.]])
    active = torch.tensor([[True, False, True, False]])
    left = torch.tensor([[4., 0., -6., 0.]])
    right = torch.tensor([[-3., 0., -6., 0.]])
    inputs = torch.eye(4)
    changed = quota_preserving_swaps(steps, active, ((inputs, left), (inputs, right)),
                                     seed=3, block_width=4, sweeps=2)
    assert torch.equal(changed, active)
