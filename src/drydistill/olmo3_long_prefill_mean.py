"""Prototype exact-order prefill RMS reduction without full-width FP32 scratch."""

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from .olmo3_b2_prefill_short_terms import _square_prefill_inputs
from .olmo3_b2_rms_scalar_write import CompactOlmo3RMSScalarWritePairs, _ScalarWritePair, _variance_restore


@triton.jit
def _read_squared(thin, inverse, repair, stride, slot, row, column):
    ix = tl.load(inverse + column)
    value = tl.load(thin + row * stride + ix, ix >= 0, 0)
    x = tl.where(slot == column, repair, value).to(tl.float32)
    return x * x


@triton.jit
def _native_order_row_mean(thin, inverse, rank, diagonal, energy, mean, stride, slot, row, lane):
    raw = tl.load(rank + row) + tl.load(diagonal + row)
    repair = tl.cast(tl.sqrt_rn(raw), tl.bfloat16, fp_downcast_rounding="rtne")
    tl.store(energy + row + tl.full((1, 32), 0, tl.int32), repair, lane == 0)
    col = 4 * lane
    a = tl.full((4, 32), 0, tl.float32)
    b, c, d = a, a, a
    # ATen float32 contiguous vectorized reducer: four running sums per lane,
    # each visiting 128 output coordinates at a time, then lane-local left fold.
    for block in range(32):
        offset = block * 128 + col
        a += _read_squared(thin, inverse, repair, stride, slot, row, offset)
        b += _read_squared(thin, inverse, repair, stride, slot, row, offset + 1)
        c += _read_squared(thin, inverse, repair, stride, slot, row, offset + 2)
        d += _read_squared(thin, inverse, repair, stride, slot, row, offset + 3)
    total = ((a + b) + c) + d
    for power in tl.static_range(4, -1, -1):
        other = tl.inline_asm_elementwise(
            "shfl.sync.bfly.b32 $0, $1, $2, 31, -1;", constraints="=f,f,r",
            args=[total, 1 << power], dtype=tl.float32, is_pure=True, pack=1,
        )
        total += other
    tl.store(mean + row + tl.full((1, 32), 0, tl.int32), total * (1. / 4096), lane == 0)


@triton.jit(do_not_specialize=["qstride", "kstride", "qslot", "kslot"])
def _paired_native_order_mean(q, k, qm, km, qr, kr, qd, kd, qe, ke, qmean, kmean, qstride, kstride, qslot, kslot):
    row = (4 * tl.program_id(1) + tl.arange(0, 4))[:, None]
    lane = tl.arange(0, 32)[None, :]
    if tl.program_id(0) == 0:
        _native_order_row_mean(q, qm, qr, qd, qe, qmean, qstride, qslot, row, lane)
    else:
        _native_order_row_mean(k, km, kr, kd, ke, kmean, kstride, kslot, row, lane)


class _NativeOrderPrefillPair(_ScalarWritePair):
    def normalized(self, hidden):
        if hidden.shape != (2, 1280, 4096):
            return super().normalized(hidden)
        thin = tuple(F.linear(hidden, weight) for weight in self.weights)
        strides = [output.shape[-1] for output in thin]
        rows, block, rank = 2560, 512, 8
        square = torch.empty_like(hidden, dtype=torch.float32)
        scratch = tuple(hidden.new_empty((2, 1280, rank), dtype=torch.float32) for _ in self.modules)
        _square_prefill_inputs[(rows, 4096 // block)](
            hidden, *thin, *strides, *self.active, square, *scratch, 4096, block, rank, enable_fp_fusion=False,
        )
        ranks = tuple(t.sum(-1) for t in scratch)
        diagonal = tuple(square @ d for d in self.diagonal)
        energy, means = self.mean_and_carrier(hidden, thin, ranks, diagonal)
        out = tuple(torch.empty_like(hidden) for _ in self.modules)
        _variance_restore[(2, rows * 4096 // block)](
            *thin, *self.inverse, *energy, *means, *self.gain, *out, *strides, *self.slots,
            self.width, block, *self.eps, enable_fp_fusion=False,
        )
        return out

    def mean_and_carrier(self, hidden, thin, ranks, diagonal):
        energy = tuple(hidden.new_empty(hidden.shape[:2]) for _ in self.modules)
        means = tuple(hidden.new_empty((*hidden.shape[:2], 1), dtype=torch.float32) for _ in self.modules)
        strides = [output.shape[-1] for output in thin]
        _paired_native_order_mean[(2, 640)](
            *thin, *self.inverse, *ranks, *diagonal, *energy, *means, *strides, *self.slots,
            num_warps=4, enable_fp_fusion=False,
        )
        return energy, means


class CompactOlmo3NativeOrderPrefillPairs(CompactOlmo3RMSScalarWritePairs):
    """Optional B2x1280 path; callers must validate the installed native mean."""

    @torch.inference_mode()
    def __init__(self, model, *, short_rank=True, paired_prefill=True):
        super().__init__(model, short_rank=short_rank, paired_prefill=paired_prefill)
        self.pairs = [_NativeOrderPrefillPair(layer.self_attn, short_rank=True, paired_prefill=True)
                      for layer in model.model.layers]
        if any((p.input_width, p.width) != (4096, 4096) for p in self.pairs):
            raise ValueError("Require a 4096-wide native mean and compact value geometry")
