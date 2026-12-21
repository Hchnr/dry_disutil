import pytest

from scripts.ifeval_swiglu_stop import split_positions


def test_terminal_bank_only_gets_positions_after_the_complete_content():
    content, terminal = split_positions([[8, 7, 6, 99], [11, 4, 99]], [99, 98])
    assert content == [0, 1, 2, 4, 5]
    assert terminal == [3, 6]


@pytest.mark.parametrize("tokens", [[99], [7, 99, 4, 99], [7, 9]])
def test_terminal_bank_rejects_incomplete_or_prematurely_stopped_trajectories(tokens):
    with pytest.raises(ValueError, match="one actual stop"):
        split_positions([tokens], [99])
