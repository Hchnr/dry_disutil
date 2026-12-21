import torch

from scripts.ifeval_instruction_branch import first_branch


def test_first_natural_branch_retains_shared_history_and_margins():
    anchor = {"token_ids": [0, 1, 2], "logits": torch.tensor([[3, 1, 0], [0, 2, 1], [1, 0, 3]])}
    teacher = {"token_ids": [0, 2, 0], "logits": torch.tensor([[3, 0, 1], [0, 2, 4], [3, 0, 0]])}
    branch = first_branch(anchor, teacher, 0.125)
    assert branch == {
        "position": 1,
        "teacher_token": 2,
        "anchor_token": 1,
        "teacher_margin": 2.0,
        "actual_anchor_margin": -1.0,
        "qualifies": True,
    }


def test_first_branch_does_not_pick_a_later_position_after_a_weak_divergence():
    anchor = {"token_ids": [0, 1], "logits": torch.tensor([[1.1, 1.0], [0, 8]])}
    teacher = {"token_ids": [1, 0], "logits": torch.tensor([[1.0, 1.1], [9, 0]])}
    assert first_branch(anchor, teacher, 0.125)["qualifies"] is False
    assert first_branch(anchor, anchor, 0.125) is None
