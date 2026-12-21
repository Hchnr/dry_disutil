import os

import pytest
import torch
import triton

from drydistill.olmo3_direct_slot_fold import ORDER, DirectSlotFold, FoldInput
from drydistill.olmo3_slot_projection_dispatch import _ordered_fold
from drydistill.olmo3_slot_shared_rms_rope import SharedRMSRoPE


@pytest.mark.parametrize("rows,orders,parts", (
    (31, ("fp32_forward", "serial_bf16"), (1, 8)),
    (173, ("bf16_parts", "fp32_forward"), (4, 0)),
    (401, ("serial_bf16", "bf16_parts"), (5, 7)),
    (777, ("fp32_forward", "serial_bf16"), (4, 3)),
))
@torch.inference_mode()
def test_direct_fold_repeats_native_rounding_and_rotary_bits(rows, orders, parts):
    original_path = os.environ.get("DRYD_RMS_BINARY")
    direct_path = os.environ.get("DRYD_DIRECT_FOLD_BINARY")
    if not (torch.cuda.is_available() and original_path and direct_path):
        pytest.skip("Requires H100 and the original and direct-fold CUDA modules")
    device = torch.device("cuda", torch.cuda.current_device())
    base = SharedRMSRoPE(original_path, device, cooperative=True)
    direct = DirectSlotFold(direct_path, base)
    rng = torch.Generator(device=device).manual_seed(80829)
    width, keep, slots = 4096, (783, 926), (4094, 4095)
    args = {"device": device, "generator": rng}

    def rand(shape):
        return torch.randn(shape, **args)

    sides, thin, inverse, rank = [], [], [], []
    for n, order, count in zip(keep, orders, parts, strict=True):
        cols = n + 8
        slim = (rand((1, rows, cols)) * 2).to(torch.bfloat16)
        if count:
            pitch = triton.cdiv(cols, 8) * 8
            scratch = rand((count, rows, pitch)) * torch.exp2(torch.randint(-7, 7, (count, rows, 1), **args).float())
            _ordered_fold[(triton.cdiv(rows * cols, 256),)](
                scratch, slim, rows, cols, pitch, count, order, 256, enable_fp_fusion=False,
            )
            sides.append(FoldInput(scratch, pitch, count, ORDER[order]))
        else:
            sides.append(FoldInput(slim, cols))
        thin.append(slim)
        rank.append(slim[..., n:].float().square().sum(-1))
        retained = torch.randperm(width - 2, **args)[:n].sort().values
        inv = torch.full((width,), -1, device=device, dtype=torch.int32)
        inv[retained] = torch.arange(n, device=device, dtype=torch.int32)
        inverse.append(inv)

    diagonal = tuple(rand((1, rows)).abs() for _ in thin)
    gains = tuple(rand((width,)) for _ in thin)
    first = tuple(torch.empty((1, rows, width), device=device, dtype=torch.bfloat16) for _ in thin)
    second = tuple(torch.empty_like(x) for x in first)
    position = tuple(rand((1, rows, 128)).to(torch.bfloat16) for _ in thin)
    eps = (1e-6, 1e-6)
    base(thin, inverse, rank, diagonal, gains, first, position, slots, eps, dense=False)
    direct(sides, inverse, diagonal, gains, second, position, slots, keep, eps)
    assert all(a.view(torch.int16).equal(b.view(torch.int16)) for a, b in zip(first, second, strict=True))
