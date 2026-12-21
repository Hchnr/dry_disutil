"""Pair the two native-order B2 decode RMS means without wide square buffers."""

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from .olmo3_b2_prefill_rotary_restore import CompactOlmo3PrefillRotaryPairs, _RotaryRestorePair
from .olmo3_b2_rms_scalar_write import _variance_restore

DECODE = (2, 1, 4096)


@triton.jit
def _square(thin, index_map, repair, stride, slot, row, col):
    index = tl.load(index_map + col)
    value = tl.load(thin + row * stride + index, index >= 0, 0)
    value = tl.where(col == slot, repair, value).to(tl.float32)
    return value * value


@triton.jit
def _native_b2_mean(thin, index_map, rank, diagonal, energy, mean, stride, slot, row):
    threads = tl.arange(0, 256)
    repair = tl.cast(tl.sqrt_rn(tl.load(rank + row) + tl.load(diagonal + row)),
                     tl.bfloat16, fp_downcast_rounding="rtne")
    col = 4 * threads
    a = tl.full((256,), 0, tl.float32)
    b, c, d = a, a, a
    # The local ATen vectorized reduce uses block.x=256 for two separate
    # width-4096 rows. Each lane visits four vectors, then left folds.
    for block in tl.static_range(4):
        base = block * 1024 + col
        a += _square(thin, index_map, repair, stride, slot, row, base)
        b += _square(thin, index_map, repair, stride, slot, row, base + 1)
        c += _square(thin, index_map, repair, stride, slot, row, base + 2)
        d += _square(thin, index_map, repair, stride, slot, row, base + 3)
    reduced = ((a + b) + c) + d
    # Every branch entering lane zero has the same operand order as the
    # native shared-memory and shuffle-down tree. Other lanes need no store.
    for bit in tl.static_range(7, -1, -1):
        reduced += tl.gather(reduced, threads ^ (1 << bit), 0)
    tl.store(energy + row + tl.full((256,), 0, tl.int32), repair, threads == 0)
    tl.store(mean + row + tl.full((256,), 0, tl.int32), reduced * (1. / 4096), threads == 0)


@triton.jit(do_not_specialize=["qstride", "kstride", "qslot", "kslot"])
def _paired_decode_mean(q, k, qm, km, qr, kr, qd, kd, qe, ke, qmean, kmean, qstride, kstride, qslot, kslot):
    side, row = tl.program_id(0), tl.program_id(1)
    if side == 0:
        _native_b2_mean(q, qm, qr, qd, qe, qmean, qstride, qslot, row)
    else:
        _native_b2_mean(k, km, kr, kd, ke, kmean, kstride, kslot, row)


class _DecodeMeanPair(_RotaryRestorePair):
    def mean_and_carrier(self, hidden, thin, ranks, diagonal):
        energy = tuple(hidden.new_empty((2, 1)) for _ in thin)
        means = tuple(hidden.new_empty((2, 1, 1), dtype=torch.float32) for _ in thin)
        _paired_decode_mean[(2, 2)](
            *thin, *self.inverse, *ranks, *diagonal, *energy, *means, *(t.shape[-1] for t in thin), *self.slots,
            num_warps=8, enable_fp_fusion=False,
        )
        return energy, means

    def normalized(self, hidden):
        if hidden.shape != DECODE:
            return super().normalized(hidden)
        thin = tuple(F.linear(hidden, w) for w in self.weights)
        strides = tuple(t.shape[-1] for t in thin)
        square, ranks = self.short_terms(hidden, thin, strides)
        diagonal = tuple(square @ d for d in self.diagonal)
        energy, means = self.mean_and_carrier(hidden, thin, ranks, diagonal)
        output = tuple(torch.empty_like(hidden) for _ in thin)
        _variance_restore[(2, 16)](
            *thin, *self.inverse, *energy, *means, *self.gain, *output, *strides, *self.slots, 4096, 512, *self.eps,
            enable_fp_fusion=False,
        )
        return output


class CompactOlmo3B2DecodeNativeMean(CompactOlmo3PrefillRotaryPairs):
    """Use the registered native-order RMS tree only for the exact B2 decode shape."""

    @torch.inference_mode()
    def __init__(self, model, *, short_rank=True, paired_prefill=True):
        super().__init__(model, short_rank=short_rank, paired_prefill=paired_prefill)
        self.pairs = [_DecodeMeanPair(attention, short_rank=True, paired_prefill=True)
                      for attention in self.attentions]
