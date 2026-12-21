import pytest
import torch

from drydistill.olmo3_slot_projection_dispatch import _ordered_fold

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires a CUDA Triton device")


@pytest.mark.parametrize("order", ["serial_bf16", "fp32_forward", "bf16_parts"])
def test_split_fold_matches_explicit_rounding_at_logical_width(order):
    generator = torch.Generator(device="cuda").manual_seed(479)
    parts, rows, width, pitch = 4, 5, 67, 72
    workspace = torch.randn(parts, rows, pitch, device="cuda", generator=generator)
    workspace[:, :, width:] = float("nan")
    workspace[:, 0, 0] = torch.tensor([1.0, 0.0025, 0.0025, -1.0], device="cuda")

    partial = workspace[:, :, :width]
    if order == "bf16_parts":
        partial = partial.bfloat16().float()
    expected = partial[0]
    if order == "serial_bf16":
        expected = expected.bfloat16().float()
    for value in partial[1:]:
        expected = expected + value
        if order == "serial_bf16":
            expected = expected.bfloat16().float()

    actual = torch.empty(rows, width, device="cuda", dtype=torch.bfloat16)
    _ordered_fold[(2,)](workspace, actual, rows, width, pitch, parts, order, 256, enable_fp_fusion=False)
    assert actual.view(torch.int16).equal(expected.bfloat16().view(torch.int16))
    if order == "serial_bf16":
        assert float(actual[0, 0]) == 0
    else:
        assert float(actual[0, 0]) > 0
