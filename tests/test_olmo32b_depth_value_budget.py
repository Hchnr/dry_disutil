import torch

from scripts.olmo32b_group_value_depth_transport import allocate, refold


def test_allocating_between_depth_bands_leaves_middle_masks_untouched():
    control = {i: [120] * 8 for i in (0, 16, 32, 48)}
    costs = {i: torch.arange(5, dtype=torch.float64).square().repeat(8, 1) for i in control}

    widths, drops = allocate(control, costs, (16, 0, 0, -16))

    assert drops == [80, 64, 64, 48]
    assert widths[16] == widths[32] == [120] * 8
    assert sum(drops) == 256


def test_common_input_fold_can_use_a_retained_value_from_another_group():
    hidden = 8
    widths = [3, 4]
    queries = 5
    teacher_value = torch.eye(hidden).reshape(2, 4, hidden)
    teacher_value[1, 0] = teacher_value[0, 3]
    teacher_output = torch.zeros((2, queries, hidden, 4))
    teacher_output[0, :, 0, 3] = 0.2
    teacher_output[:, :, 1, :3] = 0.25
    packed_value = torch.cat([row[:width] for row, width in zip(teacher_value, widths, strict=True)]).bfloat16()
    packed_output = torch.cat([row[..., :width].transpose(0, 1).reshape(hidden, -1)
                               for row, width in zip(teacher_output, widths, strict=True)], dim=1).bfloat16()

    folded, audit = refold(teacher_value, teacher_output, packed_value, packed_output, widths, torch.ones(hidden))

    assert folded.shape == packed_output.shape
    assert folded.dtype == torch.bfloat16
    assert folded[0, :queries * widths[0]].eq(0).all()
    assert folded[0, queries * widths[0]:].abs().sum() > 0
    assert audit["after"] < audit["before"]
