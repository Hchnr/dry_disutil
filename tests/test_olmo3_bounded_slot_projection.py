import os
from pathlib import Path

import pytest
import torch

from drydistill.olmo3_bounded_slot_projection import BoundedSlotProjectionKernel
from drydistill.olmo3_slot_projection_dispatch import ProjectionPlan, SlotProjectionKernel


def test_bounded_rows_preserve_tile_granularity():
    kernel = object.__new__(BoundedSlotProjectionKernel)
    kernel.workspace_bytes = 64 * 1024 * 1024
    plan = ProjectionPlan(7, 640, 128, 128, 8, "serial_bf16")
    rows = kernel.slab_rows(5981, 3419, plan)
    assert rows < 5981 and rows % plan.tile_m == 0
    assert kernel.workspace_elements(5981, 3419, plan) * 4 <= kernel.workspace_bytes
    assert kernel.slab_rows(5, 3419, plan) == 5


@torch.inference_mode()
@pytest.mark.parametrize("order", ["serial_bf16", "fp32_forward"])
def test_bounded_projection_matches_single_slab_with_an_odd_tail(order):
    binary = os.environ.get("OLMO3_SLOT_PROJECTION_BINARY")
    if binary is None or not Path(binary).is_file() or not torch.cuda.is_available():
        pytest.skip("Requires the compiled H100 projection backend")
    if torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("Requires a Hopper accelerator")
    device = torch.device("cuda")
    rng = torch.Generator(device=device).manual_seed(407)
    hidden = torch.randn((1, 389, 4096), device=device, dtype=torch.bfloat16, generator=rng)
    weight = torch.randn((147, 4096), device=device, dtype=torch.bfloat16, generator=rng)
    plan = ProjectionPlan(3, 1408, 128, 128, 8, order)
    cap = 128 * 152 * 3 * 4
    reference = SlotProjectionKernel(binary, device).project(hidden, weight, plan)
    kernel = BoundedSlotProjectionKernel(binary, device, cap)
    candidate = kernel.project(hidden, weight, plan)
    assert candidate.view(torch.int16).equal(reference.view(torch.int16))
    assert kernel.workspace.nbytes == cap
