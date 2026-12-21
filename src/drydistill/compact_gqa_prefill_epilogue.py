"""Fuse pointwise launch and materialization around the native compact GQA GEMMs."""

from contextlib import nullcontext

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from .compact_gqa_prefill_norm import CompactGQAPrefillNorm, _Pair


@triton.jit(do_not_specialize=["qstride", "kstride", "qkeep", "kkeep"])
def _square_inputs(hidden, q, k, square, qr, kr, qstride, kstride, qkeep, kkeep,
                   WIDTH: tl.constexpr, BLOCK: tl.constexpr, RANK: tl.constexpr):
    row, tile = tl.program_id(0), tl.program_id(1)
    offset = row * WIDTH + tile * BLOCK + tl.arange(0, BLOCK)
    value = tl.load(hidden + offset).to(tl.float32)
    tl.store(square + offset, value * value)
    if tile == 0:
        i = tl.arange(0, RANK)
        q_tail = tl.load(q + row * qstride + qkeep + i).to(tl.float32)
        k_tail = tl.load(k + row * kstride + kkeep + i).to(tl.float32)
        tl.store(qr + row * RANK + i, q_tail * q_tail)
        tl.store(kr + row * RANK + i, k_tail * k_tail)


@triton.jit
def _write_side(thin, inverse, rank, diag, variance, gain, out, tile, stride, slot,
                WIDTH: tl.constexpr, BLOCK: tl.constexpr, EPS: tl.constexpr,
                DIAG: tl.constexpr, NORMALIZE: tl.constexpr):
    index = tile * BLOCK + tl.arange(0, BLOCK)
    row = tile // (WIDTH // BLOCK)
    col = index % WIDTH
    energy = tl.load(rank + row)
    if DIAG:
        energy += tl.load(diag + row)
    carrier = tl.sqrt_rn(energy).to(tl.bfloat16).to(tl.float32)
    src = tl.load(inverse + col)
    value = tl.load(thin + row * stride + src, src >= 0, other=0).to(tl.float32)
    value = tl.where(col == slot, carrier, value)
    if NORMALIZE:
        inv_rms = tl.rsqrt(tl.load(variance + row) + EPS)
        value = tl.load(gain + col).to(tl.float32) * (value * inv_rms)
    else:
        value = value * value
    tl.store(out + index, value)


@triton.jit(do_not_specialize=["q_tiles", "q_stride", "k_stride", "q_slot", "k_slot"])
def _pair_write(q, k, qi, ki, qr, kr, qd, kd, qv, kv, qg, kg, outq, outk,
                q_tiles, q_stride, k_stride, q_slot, k_slot, Q: tl.constexpr, K: tl.constexpr,
                BLOCK: tl.constexpr, QEPS: tl.constexpr, KEPS: tl.constexpr, NORMALIZE: tl.constexpr):
    tile = tl.program_id(0)
    if tile < q_tiles:
        _write_side(q, qi, qr, qd, qv, qg, outq, tile, q_stride, q_slot, Q, BLOCK, QEPS, True, NORMALIZE)
    else:
        _write_side(k, ki, kr, kd, kv, kg, outk, tile - q_tiles, k_stride, k_slot, K, BLOCK, KEPS, False, NORMALIZE)


class EpiloguePair(_Pair):
    def __init__(self, attention, rows):
        super().__init__(attention, rows)
        q, k = self.sides
        if q.module.rank != 17 or q.diagonal is None or k.module.rank != 16 or k.diagonal is not None:
            raise ValueError("Expected the frozen asymmetric 32B carrier configuration")
        self.trace = None

    def normalize(self, hidden):
        q, k = self.sides
        mark = self.trace.mark if self.trace is not None else lambda *_: nullcontext()
        with mark("q_gemm"):
            thin_q = F.linear(hidden, q.module.weight[:-1])
        with mark("k_gemm"):
            thin_k = F.linear(hidden, k.module.weight)
        with mark("carry_squares"):
            hidden_square = torch.empty_like(hidden, dtype=torch.float32)
            q_square, k_square = (hidden.new_empty((*hidden.shape[:-1], 16), dtype=torch.float32) for _ in (q, k))
            rows = hidden.shape[0] * hidden.shape[1]
            block = 512
            with torch.cuda.device(hidden.device):
                _square_inputs[(rows, 5120 // block)](hidden, thin_q, thin_k, hidden_square, q_square, k_square,
                                                       thin_q.shape[-1], thin_k.shape[-1], q.active, k.active,
                                                       5120, block, 16, enable_fp_fusion=False)
        with mark("carrier_reduction"):
            rank = (q_square.sum(-1), k_square.sum(-1))
            diagonal = hidden_square @ q.diagonal
        del hidden_square

        shapes = tuple((*hidden.shape[:-1], w) for w in self.widths)
        squared = tuple(hidden.new_empty(shape, dtype=torch.float32) for shape in shapes)
        output = tuple(hidden.new_empty(shape) for shape in shapes)
        args = (thin_q, thin_k, q.inverse, k.inverse, *rank, diagonal, diagonal)
        gains = tuple(norm.weight for norm in self.norms)
        eps = tuple(norm.variance_epsilon for norm in self.norms)
        q_tiles = rows * self.widths[0] // block
        tiles = rows * sum(self.widths) // block
        tail = (q_tiles, thin_q.shape[-1], thin_k.shape[-1], q.module.energy_slot, k.module.energy_slot,
                *self.widths, block, *eps)
        with torch.cuda.device(hidden.device):
            with mark("restore_square"):
                _pair_write[(tiles,)](*args, *rank, *gains, *squared, *tail, False, enable_fp_fusion=False)
            with mark("rms_mean"):
                mean = tuple(value.mean(-1, keepdim=True) for value in squared)
            with mark("norm_writeback"):
                _pair_write[(tiles,)](*args, *mean, *gains, *output, *tail, True, enable_fp_fusion=False)
        return output


class CompactGQAPrefillEpilogue(CompactGQAPrefillNorm):
    """Keep the original GEMM dispatch while combining only prefill pointwise launches."""

    @torch.inference_mode()
    def __init__(self, model, runtime):
        if model.training or model.config.model_type != "olmo3":
            raise ValueError("Expected an evaluation OLMo 3 model")
        self.pairs = [EpiloguePair(layer.self_attn, rows) for layer, rows in
                      zip(model.model.layers, runtime.rows.pairs, strict=True)]
        self.enabled = False
