import pytest
import torch

from drydistill.olmo_prefix_splice import Splice
from scripts.audit_olmo31_winning_prefix_geometry import split_margin


def test_forcing_starts_at_an_exact_native_fork_and_releases():
    splice = Splice((0, 1), 2, (3, 4))
    responses = [0, 1, 2, 0, 1]
    actual = [splice.choice(token, torch.arange(6)) for token in responses]
    assert actual == [0, 1, 3, 4, 1]
    assert splice.first_agreed and splice.applied == [3, 4]
    assert splice.margins == [1., 4.]


@pytest.mark.parametrize("native", [(0, 2, 2, 0), (0, 1, 5, 0)])
def test_divergent_prefix_or_first_action_keeps_native_choices(native):
    splice = Splice((0, 1), 2, (3, 4))
    assert tuple(splice.choice(token, torch.arange(6)) for token in native) == native
    assert not splice.first_agreed and not splice.applied


def test_symmetric_decomposition_recovers_margin_change():
    x, y = [1., 2.], [2., 4.]
    a, b = [1., 3.], [2., 4.]
    weight, state, change = split_margin(x, y, a, b)
    assert weight + state == change
    assert change == 13.
    assert split_margin(x, x, a, b) == (3., 0., 3.)
    assert split_margin(x, y, a, a) == (0., 7., 7.)
