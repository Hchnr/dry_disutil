"""Decode Qwen's existing sparse BF16 down pack with a small integer rank index."""

from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F
import triton
import triton.language as tl

from . import qwen_ffn_down_tiles as prior

WORD = 32


@triton.jit
def _unpack_with_rank(Packed, Bits, Prefix, Out, N: tl.constexpr, T: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    tile = i // T
    word, offset = tile // 32, tile % 32
    bits = tl.load(Bits + word, i < N, other=0).to(tl.uint32)
    prefix = tl.load(Prefix + word, i < N, other=0)
    bit = tl.full((BLOCK,), 1, tl.uint32) << offset
    previous = bits & (bit - 1)
    no_more = tl.inline_asm_elementwise(
        asm="popc.b32 $0, $1;", constraints="=r,r", args=[previous], dtype=tl.int32,
        is_pure=True, pack=1,
    )
    rank = tile - prefix - no_more
    value = tl.load(Packed + rank * T + i % T, (i < N) & ((bits & bit) == 0), other=0)
    tl.store(Out + i, value, i < N)


class BitmapBF16Down(nn.Module):
    """Replace one int32 per original tile with one mask and prefix per 32 tiles."""

    def __init__(self, hidden, intermediate, removed, device=None):
        super().__init__()
        total = hidden * intermediate
        groups = (total + prior.TILE - 1) // prior.TILE
        remove = removed.long().cpu()
        if (not len(remove) or not torch.equal(remove, remove.unique(sorted=True))
                or remove.min() < 0 or remove.max() >= total // prior.TILE):
            raise ValueError("Expected distinct complete physical removed down tiles")
        words = (groups + WORD - 1) // WORD
        ordinal = remove // WORD
        bits = torch.zeros(words, dtype=torch.int64)
        flags = 1 << remove.remainder(WORD)
        bits.scatter_add_(0, ordinal, flags)
        counts = torch.bincount(ordinal, minlength=words).to(torch.int32)
        prefix = counts.cumsum(0, dtype=torch.int32) - counts
        self.register_buffer("removed_bitmap", bits.to(torch.int32), persistent=False)
        self.register_buffer("removed_prefix", prefix, persistent=False)
        self.weight = nn.Parameter(
            torch.empty(total - prior.TILE * len(remove), dtype=torch.bfloat16, device=device),
            requires_grad=False,
        )
        self.in_features = intermediate
        self.out_features = hidden

    def materialize(self):
        shape = self.out_features, self.in_features
        total = self.out_features * self.in_features
        if self.weight.is_cuda:
            matrix = self.weight.new_empty(shape)
            _unpack_with_rank[(triton.cdiv(total, 1024),)](
                self.weight, self.removed_bitmap, self.removed_prefix, matrix, total, prior.TILE, 1024,
            )
            return matrix
        i = torch.arange(total)
        tile = i // prior.TILE
        ordinal = tile // WORD
        bit = 1 << tile.remainder(WORD)
        bitmap = self.removed_bitmap[ordinal].long() & 0xFFFFFFFF
        lower = bitmap & (bit - 1)
        lower -= (lower >> 1) & 0x55555555
        lower = (lower & 0x33333333) + ((lower >> 2) & 0x33333333)
        lower = (lower + (lower >> 4)) & 0x0F0F0F0F
        count = ((lower * 0x01010101) >> 24) & 0x3F
        rank = tile - self.removed_prefix[ordinal].long() - count
        removed = (bitmap & bit).ne(0)
        gather = (rank * prior.TILE + i % prior.TILE).clamp_max(len(self.weight) - 1)
        return self.weight[gather].masked_fill(removed, 0).view(shape)

    def forward(self, hidden):
        return F.linear(hidden, self.materialize())


def load_ffn_down_tiles_bitmap(path, device, native_vocab_state):
    """Use the existing checkpoint format with a compact derived runtime map."""
    with patch.object(prior, "PackedBF16Down", BitmapBF16Down):
        return prior.load_ffn_down_tiles(path, device, native_vocab_state)
