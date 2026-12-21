"""Verify that a trainable prompt difference cannot disturb protected axes."""

import torch

from scripts.fit_olmo31_static_body_transport import protected_transport


def test_transport_fits_joint_states_and_annuls_the_protected_basis():
    identity = torch.eye(4)
    x = identity[:2].clone()
    y = x + torch.tensor([[0., .25, 0., -.5], [.25, 0., .5, 0.]])
    protected = torch.stack((identity[2], identity[3], identity[2]))
    u, change, info = protected_transport(x, y, protected, protected, .01, 5.)
    update = u @ change
    assert info["hard_rank"] == 2
    assert torch.equal(protected @ update, torch.zeros_like(protected))
    torch.testing.assert_close(x @ update, (y-x)/1.01, atol=1e-6, rtol=1e-6)
