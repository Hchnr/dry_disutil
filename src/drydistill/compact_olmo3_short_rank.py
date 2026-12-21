"""Optional paired preparation and native short-rank reduction for compact OLMo 3."""

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from .compact_decode_norm import _paired_normalize
from .compact_olmo3_energy import CompactOlmo3EnergyPairs, _EnergyPair, _paired_energy_squares


@triton.jit(do_not_specialize=["qkeep", "kkeep"])
def _prepare_squares(hidden, q, k, qkeep, kkeep, hidden_square, rank_squares,
                     BLOCK: tl.constexpr, RANK: tl.constexpr):
    tile = tl.program_id(0)
    i = tile * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(hidden + i).to(tl.float32)
    tl.store(hidden_square + i, x * x)
    if tile == 0:
        j = tl.arange(0, RANK)
        a = tl.load(q + qkeep + j).to(tl.float32)
        b = tl.load(k + kkeep + j).to(tl.float32)
        tl.store(rank_squares + j, a * a)
        tl.store(rank_squares + RANK + j, b * b)


class _ShortRankPair(_EnergyPair):
    def __init__(self, attention):
        super().__init__(attention, one_kernel=False)
        if self.ranks != (8, 8):
            raise ValueError("Expected eight native low-rank directions on each side")

    def short_terms(self, hidden, thin):
        block = 512
        rank = self.ranks[0]
        hidden_square = torch.empty_like(hidden, dtype=torch.float32)
        rank_squares = hidden.new_empty((2, 1, 1, rank), dtype=torch.float32)
        _prepare_squares[(self.input_width // block,)](
            hidden, *thin, *self.active, hidden_square, rank_squares, block, rank,
            enable_fp_fusion=False,
        )
        return hidden_square, rank_squares.sum(-1).unbind(0)

    def normalized(self, hidden):
        thin = tuple(F.linear(hidden, w) for w in self.weights)
        square, lowrank = self.short_terms(hidden, thin)
        raw = [rank + (square @ d) for rank, d in zip(lowrank, self.diagonal, strict=True)]

        energy = tuple(hidden.new_empty((1, 1)) for _ in self.modules)
        pow_rows = hidden.new_empty((2, 1, 1, self.width), dtype=torch.float32)
        grid = 2, self.width // 512
        _paired_energy_squares[grid](
            *thin, *self.inverse, *raw, *energy, pow_rows, *self.slots, self.width, 512,
            enable_fp_fusion=False,
        )
        scales = [(row.mean(-1, keepdim=True) + eps).rsqrt()
                  for row, eps in zip(pow_rows, self.eps, strict=True)]
        out = tuple(hidden.new_empty((1, 1, self.width)) for _ in self.modules)
        _paired_normalize[grid](
            *thin, *self.inverse, *energy, *scales, *self.gain, *out, *self.slots, 512,
            enable_fp_fusion=False,
        )
        return out


class CompactOlmo3ShortRankPairs(CompactOlmo3EnergyPairs):
    """Group only short repair reductions and share their pointwise preparation."""

    @torch.inference_mode()
    def __init__(self, model):
        if model.training or model.device.type != "cuda" or model.config.model_type != "olmo3":
            raise ValueError("Expected an evaluation OLMo 3 CUDA model")
        self.pairs = [_ShortRankPair(layer.self_attn) for layer in model.model.layers]
        self.stream = torch.cuda.current_stream(model.device)
        self.running = False
        self.resident_extra_bytes = sum(
            tensor.numel() * tensor.element_size()
            for pair in self.pairs
            for tensor in (*pair.diagonal, *pair.inverse, *pair.gain)
        )
