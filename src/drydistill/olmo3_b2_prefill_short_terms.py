"""Opt-in pointwise fusion for the exact native OLMo B2 prefill path."""

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from .compact_olmo3_b2 import CompactOlmo3B2Pairs, _Olmo3Pair, _b2_energy_squares
from .compact_olmo3_prefill_norm import _paired_prefill_write


@triton.jit(do_not_specialize=["qstride", "kstride", "qkeep", "kkeep"])
def _square_prefill_inputs(hidden, q, k, qstride, kstride, qkeep, kkeep, hidden_out, rank_q, rank_k,
                           WIDTH: tl.constexpr, BLOCK: tl.constexpr, RANK: tl.constexpr):
    row, tile = tl.program_id(0), tl.program_id(1)
    i = row * WIDTH + tile * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(hidden + i).to(tl.float32)
    tl.store(hidden_out + i, x * x)
    if tile == 0:
        offset = tl.arange(0, RANK)
        q_tail = tl.load(q + row * qstride + qkeep + offset).to(tl.float32)
        k_tail = tl.load(k + row * kstride + kkeep + offset).to(tl.float32)
        tl.store(rank_q + row * RANK + offset, q_tail * q_tail)
        tl.store(rank_k + row * RANK + offset, k_tail * k_tail)


class _GroupedPrefillPair(_Olmo3Pair):
    def normalized(self, hidden):
        if hidden.shape[1] == 1:
            return super().normalized(hidden)
        # Keep exactly the original BF16 GEMMs, rank sums, diagonal products and RMS reductions.
        thin = tuple(F.linear(hidden, weight) for weight in self.weights)
        strides = tuple(value.shape[-1] for value in thin)
        rows = hidden.shape[0] * hidden.shape[1]
        block, rank = 512, 8
        hidden_square = torch.empty_like(hidden, dtype=torch.float32)
        rank_square = tuple(hidden.new_empty((*hidden.shape[:2], rank), dtype=torch.float32) for _ in self.modules)
        _square_prefill_inputs[(rows, self.input_width // block)](
            hidden, *thin, *strides, *self.active, hidden_square, *rank_square, self.input_width, block, rank,
            enable_fp_fusion=False,
        )
        raw = tuple(squares.sum(-1) + hidden_square @ diagonal
                    for squares, diagonal in zip(rank_square, self.diagonal, strict=True))
        energy = tuple(hidden.new_empty(hidden.shape[:2]) for _ in self.modules)
        restored_squares = tuple(torch.empty_like(hidden, dtype=torch.float32) for _ in self.modules)
        grid = 2, rows * self.width // block
        _b2_energy_squares[grid](
            *thin, *self.inverse, *raw, *energy, *restored_squares, *strides, *self.slots,
            self.width, block, enable_fp_fusion=False,
        )
        scales = tuple((square.mean(-1, keepdim=True) + eps).rsqrt()
                       for square, eps in zip(restored_squares, self.eps, strict=True))
        out = tuple(torch.empty_like(hidden) for _ in self.modules)
        _paired_prefill_write[grid](
            *thin, *self.inverse, *energy, *scales, *self.gain, *out, *strides, *self.slots,
            self.width, block, enable_fp_fusion=False,
        )
        return out


class CompactOlmo3GroupedPrefillPairs(CompactOlmo3B2Pairs):
    """Run the existing B2 step kernel and the multi-token preparation fusion."""

    @torch.inference_mode()
    def __init__(self, model, *, short_rank=True, paired_prefill=True):
        if (model.training or model.device.type != "cuda" or model.config.model_type != "olmo3"
                or not short_rank or not paired_prefill):
            raise ValueError("The new prefill requires the existing short-rank paired B2 path")
        self.pairs = [_GroupedPrefillPair(layer.self_attn, short_rank=True, paired_prefill=True)
                      for layer in model.model.layers]
        if any(pair.input_width % 512 or pair.width % 512 for pair in self.pairs):
            raise ValueError("Unsupported tile geometry for the grouped prefill")
        self.stream = torch.cuda.current_stream(model.device)
        self.running = False
