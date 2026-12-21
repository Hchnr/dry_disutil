"""Fuse the exact eight-term FP32 carrier sum into compact slot prefill preparation."""

import torch
import triton
import triton.language as tl

from . import olmo3_slot_prefill_rotary as geometry
from .olmo3_slot_shared_rms_rope import SharedSlotPrefillRotary, _SharedCompactPair


@triton.jit
def _square_value(pointer, offset: tl.constexpr):
    value = tl.load(pointer + offset).to(tl.float32)
    return value * value


@triton.jit
def _native_rank8(pointer):
    a0 = _square_value(pointer, 0) + _square_value(pointer, 4)
    a1 = _square_value(pointer, 1) + _square_value(pointer, 5)
    a2 = _square_value(pointer, 2) + _square_value(pointer, 6)
    a3 = _square_value(pointer, 3) + _square_value(pointer, 7)
    return (a0 + a2) + (a1 + a3)


@triton.jit(do_not_specialize=["q_stride", "k_stride", "q_keep", "k_keep"])
def _square_rank8(hidden, query, key, q_stride, k_stride, q_keep, k_keep,
                  square, rank_q, rank_k, WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    row, tile = tl.program_id(0), tl.program_id(1)
    col = tile * BLOCK + tl.arange(0, BLOCK)
    i = row * WIDTH + col
    value = tl.load(hidden + i).to(tl.float32)
    tl.store(square + i, value * value)
    if tile == 0:
        tl.store(rank_q + row, _native_rank8(query + row * q_stride + q_keep))
        tl.store(rank_k + row, _native_rank8(key + row * k_stride + k_keep))


class _RankPair(_SharedCompactPair):
    def normalized(self, hidden):
        if not self.kernel.uses(hidden, self.position):
            return super().normalized(hidden)
        thin = tuple(geometry.F.linear(hidden, weight) for weight in self.weights)
        rows, block = hidden.shape[1], 512
        square = torch.empty_like(hidden, dtype=torch.float32)
        rank = tuple(hidden.new_empty((1, rows), dtype=torch.float32) for _ in thin)
        _square_rank8[(rows, geometry.WIDTH // block)](
            hidden, *thin, *(t.shape[-1] for t in thin), *self.active, square, *rank, geometry.WIDTH, block,
            enable_fp_fusion=False,
        )
        diagonal = tuple(square @ d for d in self.diagonal)
        out = tuple(torch.empty_like(hidden) for _ in thin)
        self.kernel(thin, self.inverse, rank, diagonal, self.gain, out, self.position, self.slots, self.eps, dense=False)
        self.rotated = out
        self.calls += 1
        self.fused_calls += 1
        return out


class Rank8SlotPrefillRotary(SharedSlotPrefillRotary):
    """Install native-order short sums on the verified ATen/H100 CTA path only."""

    @torch.inference_mode()
    def __init__(self, model, kernel):
        if not kernel.supported or not kernel.cooperative:
            raise ValueError("The rank-8 fold requires the supported native-order Hopper epilogue")
        if model.training or model.device != kernel.device or model.config.model_type != "olmo3":
            raise ValueError("Expected a matching evaluation OLMo 3 CUDA model")
        self.attentions = [block.self_attn for block in model.model.layers]
        self.pairs = [_RankPair(attention, kernel) for attention in self.attentions]
        self.stream = torch.cuda.current_stream(model.device)
        self.running = False
        self.resident_extra_bytes = sum(
            t.numel() * t.element_size() for p in self.pairs for t in (*p.diagonal, *p.inverse, *p.gain)
        )
