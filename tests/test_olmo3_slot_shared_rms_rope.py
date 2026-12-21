import os
from pathlib import Path

import pytest
import torch

from drydistill.olmo3_b2_rms_scalar_write import _energy_and_squares
from drydistill.olmo3_slot_prefill_rotary import _slot_rotary
from drydistill.olmo3_slot_shared_rms_rope import SharedRMSRoPE


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
@pytest.mark.parametrize("rows", (16, 262, 713, 1836))
@pytest.mark.parametrize("dense", (False, True))
@pytest.mark.parametrize("cooperative", (False, True))
@torch.inference_mode()
def test_shared_prefill_epilogue_matches_original_bf16_bits(rows, dense, cooperative):
    binary = os.environ.get("OLMO3_SLOT_SHARED_RMS_ROPE_BINARY")
    if binary is None or not Path(binary).is_file():
        pytest.skip("Requires the compiled shared-memory kernel")
    device = torch.device("cuda", torch.cuda.current_device())
    kernel = SharedRMSRoPE(binary, device, cooperative=cooperative)
    if not kernel.supported:
        pytest.skip("Requires the pinned H100 ATen build")
    rng = torch.Generator(device=device).manual_seed(717)
    widths = (4096, 4096) if dense else (3179, 2803)
    thin = tuple(torch.randn((1, rows, n), device=device, dtype=torch.bfloat16, generator=rng) for n in widths)
    for t in thin:
        t[:, :2, :128].fill_(-0.0)
    gain = tuple(torch.randn(4096, device=device, generator=rng).to(torch.bfloat16).float() for _ in thin)
    gain[0][:16].zero_()
    cos, sin = tuple(torch.randn((1, rows, 128), device=device, dtype=torch.bfloat16, generator=rng) for _ in thin)
    cos[:, 0].fill_(1)
    sin[:, 0].zero_()
    epsilon = (1e-5, 1e-5)
    baseline = tuple(torch.empty((1, rows, 4096), device=device, dtype=torch.bfloat16) for _ in thin)
    candidate = tuple(torch.empty_like(t) for t in baseline)
    if dense:
        identity = torch.arange(4096, device=device, dtype=torch.int32)
        inverse = (identity, identity)
        carrier, rank, diag = thin, (None, None), (None, None)
        mean = tuple(x.float().pow(2).mean(-1, keepdim=True) for x in thin)
        slots = (-1, -1)
    else:
        slots = (189, 3510)
        inverse = []
        for width in widths:
            ix = torch.full((4096,), -1, device=device, dtype=torch.int32)
            keep = torch.randperm(4096, device=device, generator=rng)[:width]
            ix[keep] = torch.arange(width, device=device, dtype=torch.int32)
            inverse.append(ix)
        rank = tuple(torch.rand(rows, device=device, generator=rng) for _ in thin)
        diag = tuple(torch.rand(rows, device=device, generator=rng) for _ in thin)
        carrier = tuple(t.new_empty((1, rows)) for t in thin)
        squares = tuple(torch.empty_like(t, dtype=torch.float32) for t in baseline)
        _energy_and_squares[(2, rows * 8)](
            *thin, *inverse, *rank, *diag, *carrier, *squares, *widths, *slots, 4096, 512,
            enable_fp_fusion=False,
        )
        mean = tuple(t.mean(-1, keepdim=True) for t in squares)
    _slot_rotary[(2, rows * 8)](
        *thin, *inverse, *carrier, *mean, *gain, *baseline, cos, sin, *widths, *slots,
        cos.stride(1), sin.stride(1), *epsilon, 256, enable_fp_fusion=False,
    )
    kernel(thin, inverse, rank, diag, gain, candidate, (cos, sin), slots, epsilon, dense=dense)
    for actual, expected in zip(candidate, baseline, strict=True):
        assert actual.view(torch.int16).equal(expected.view(torch.int16))
