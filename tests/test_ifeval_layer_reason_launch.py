import torch

from scripts.ifeval_layer_reason_launch import margin_targets


def test_reason_launch_competes_against_other_rows_and_external_top_logit():
    stages = torch.tensor([[2.0, 5.0, 1.0], [4.0, 10.0, 3.0], [1.0, 2.0, 2.0]])
    outside = torch.tensor([3.0, 9.0, 5.0])
    changes = margin_targets(stages, outside, 1.5)
    expected = torch.diag(torch.tensor([4.5, 0.5, 4.5], dtype=torch.float64))
    torch.testing.assert_close(changes, expected)
