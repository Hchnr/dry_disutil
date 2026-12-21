"""Fuse OLMo B2 RMS scalar work into the original compact coordinate passes."""

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from .compact_decode_norm_batch import _restored_batch
from .olmo3_b2_prefill_short_terms import CompactOlmo3GroupedPrefillPairs, _GroupedPrefillPair, _square_prefill_inputs


@triton.jit
def _energy_side(thin, inverse, rank, diagonal, energy, output, stride, slot, row, tile, column, index,
                 BLOCK: tl.constexpr):
    raw = tl.load(rank + row) + tl.load(diagonal + row)
    repair = tl.cast(tl.sqrt_rn(raw), tl.bfloat16, fp_downcast_rounding="rtne")
    if tile == slot // BLOCK:
        tl.store(energy + row, repair)
    src = tl.load(inverse + column)
    value = tl.load(thin + row * stride + src, src >= 0, 0)
    value = tl.where(column == slot, repair, value).to(tl.float32)
    tl.store(output + index, value * value)


@triton.jit(do_not_specialize=["qstride", "kstride", "qslot", "kslot"])
def _energy_and_squares(q, k, qm, km, qr, kr, qd, kd, qe, ke, qs, ks, qstride, kstride, qslot, kslot,
                        WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(1)
    index = pid * BLOCK + tl.arange(0, BLOCK)
    row, tile = pid // (WIDTH // BLOCK), pid % (WIDTH // BLOCK)
    column = index % WIDTH
    if tl.program_id(0) == 0:
        _energy_side(q, qm, qr, qd, qe, qs, qstride, qslot, row, tile, column, index, BLOCK)
    else:
        _energy_side(k, km, kr, kd, ke, ks, kstride, kslot, row, tile, column, index, BLOCK)


@triton.jit(do_not_specialize=["qstride", "kstride", "qslot", "kslot"])
def _variance_restore(q, k, qm, km, qe, ke, qmean, kmean, qg, kg, qout, kout, qstride, kstride,
                      qslot, kslot, WIDTH: tl.constexpr, BLOCK: tl.constexpr, Q_EPS: tl.constexpr, K_EPS: tl.constexpr):
    index = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    row, column = index // WIDTH, index % WIDTH
    if tl.program_id(0) == 0:
        value = _restored_batch(q, qm, qe, qstride, qslot, row, column).to(tl.float32)
        normalized = value * libdevice.rsqrt(tl.load(qmean + row) + Q_EPS)
        tl.store(qout + index, tl.load(qg + column) * normalized)
    else:
        value = _restored_batch(k, km, ke, kstride, kslot, row, column).to(tl.float32)
        normalized = value * libdevice.rsqrt(tl.load(kmean + row) + K_EPS)
        tl.store(kout + index, tl.load(kg + column) * normalized)


class _ScalarWritePair(_GroupedPrefillPair):
    def normalized(self, hidden):
        # Keep the registered step and prefill short reductions separate and unchanged.
        thin = tuple(F.linear(hidden, weight) for weight in self.weights)
        strides = tuple(value.shape[-1] for value in thin)
        rows = hidden.shape[0] * hidden.shape[1]
        block, rank = 512, 8
        if hidden.shape[1] == 1:
            square, ranks = self.short_terms(hidden, thin, strides)
        else:
            square = torch.empty_like(hidden, dtype=torch.float32)
            scratch = tuple(hidden.new_empty((*hidden.shape[:2], rank), dtype=torch.float32) for _ in self.modules)
            _square_prefill_inputs[(rows, self.input_width // block)](
                hidden, *thin, *strides, *self.active, square, *scratch, self.input_width, block, rank,
                enable_fp_fusion=False,
            )
            ranks = tuple(t.sum(-1) for t in scratch)
        diagonal = tuple(square @ d for d in self.diagonal)
        energy = tuple(hidden.new_empty(hidden.shape[:2]) for _ in self.modules)
        squares = tuple(torch.empty_like(hidden, dtype=torch.float32) for _ in self.modules)
        grid = 2, rows * self.width // block
        _energy_and_squares[grid](
            *thin, *self.inverse, *ranks, *diagonal, *energy, *squares, *strides, *self.slots,
            self.width, block, enable_fp_fusion=False,
        )
        means = tuple(t.mean(-1, keepdim=True) for t in squares)
        output = tuple(torch.empty_like(hidden) for _ in self.modules)
        _variance_restore[grid](
            *thin, *self.inverse, *energy, *means, *self.gain, *output, *strides, *self.slots,
            self.width, block, *self.eps, enable_fp_fusion=False,
        )
        return output


class CompactOlmo3RMSScalarWritePairs(CompactOlmo3GroupedPrefillPairs):
    """Run the original paired projections with fused repair and normalization scalars."""

    @torch.inference_mode()
    def __init__(self, model, *, short_rank=True, paired_prefill=True):
        if (model.training or model.device.type != "cuda" or model.config.model_type != "olmo3"
                or not short_rank or not paired_prefill):
            raise ValueError("The scalar writeback requires the existing short-rank CUDA B2 policy")
        self.pairs = [_ScalarWritePair(layer.self_attn, short_rank=True, paired_prefill=True)
                      for layer in model.model.layers]
        if any(p.input_width % 512 or p.width % 512 for p in self.pairs):
            raise ValueError("Unsupported tile geometry for the scalar writeback")
        self.stream = torch.cuda.current_stream(model.device)
        self.running = False
