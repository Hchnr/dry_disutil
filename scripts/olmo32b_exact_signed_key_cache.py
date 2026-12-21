"""Pack structurally zero BF16 key axes, preserving each signed zero bit."""

from functools import partial

import torch
import triton
import triton.language as tl
from transformers.cache_utils import DynamicCache


@triton.jit(do_not_specialize=["tokens", "kept", "dropped"])
def _pack_key(source, keep, discard, target, tokens, kept, dropped, src_b, src_h, src_t,
              WIDTH: tl.constexpr, T: tl.constexpr, C: tl.constexpr, WORDS: tl.constexpr):
    t = tl.program_id(0) * T + tl.arange(0, T)
    part = tl.program_id(1)
    batch = tl.program_id(2)
    packed_width = kept + tl.cdiv(dropped, 16)
    if part * C < kept:
        i = part * C + tl.arange(0, C)
        col = tl.load(keep + i, i < kept, other=0)
        index = batch * src_b + t[:, None] * src_t + (col // WIDTH)[None, :] * src_h + (col % WIDTH)[None, :]
        data = tl.load(source + index, (t[:, None] < tokens) & (i[None, :] < kept), other=0)
        to = (batch * tokens + t[:, None]) * packed_width + i[None, :]
        tl.store(target + to, data, (t[:, None] < tokens) & (i[None, :] < kept))
    else:
        word = tl.arange(0, WORDS)
        shifts = tl.arange(0, 16)
        missing = word[:, None] * 16 + shifts[None, :]
        zero_col = tl.load(discard + missing, missing < dropped, other=0)
        zero_index = ((batch * src_b + t[:, None, None] * src_t) + (zero_col // WIDTH)[None, :, :] * src_h
                      + (zero_col % WIDTH)[None, :, :])
        zero = tl.load(source + zero_index, (t[:, None, None] < tokens) & (missing[None, :, :] < dropped), other=0)
        bits = (zero.to(tl.uint32) >> 15) << shifts[None, None, :]
        packed = tl.sum(bits, axis=2).to(tl.uint16)
        packed_offset = (batch * tokens + t[:, None]) * packed_width + kept + word[None, :]
        tl.store(target + packed_offset, packed, (t[:, None] < tokens) & (word[None, :] * 16 < dropped))


@triton.jit(do_not_specialize=["tokens", "kept"])
def _unpack_key(source, mapping, target, tokens, kept, src_b, src_t,
                HEADS: tl.constexpr, WIDTH: tl.constexpr, T: tl.constexpr):
    t = tl.program_id(0) * T + tl.arange(0, T)
    head = tl.program_id(1)
    batch = tl.program_id(2)
    col = tl.arange(0, WIDTH)
    code = tl.load(mapping + head * WIDTH + col)
    missing = tl.maximum(-code - 1, 0)
    where = tl.where(code < 0, kept + missing // 16, code)
    word = tl.load(source + batch * src_b + t[:, None] * src_t + where[None, :], t[:, None] < tokens, other=0)
    sign = (((word.to(tl.uint32) >> (missing % 16)[None, :]) & 1) << 15).to(tl.uint16)
    data = tl.where(code[None, :] < 0, sign, word)
    to = ((batch * HEADS + head) * tokens + t[:, None]) * WIDTH + col[None, :]
    tl.store(target + to, data, t[:, None] < tokens)


class KeyLayout:
    def __init__(self, gain, heads, width):
        if width != 128 or gain.numel() != heads * width or gain.dtype != torch.bfloat16:
            raise ValueError("Signed key packing requires the native 128-wide BF16 projection")
        dropped = gain.view(heads, width) == 0
        dropped = (dropped & dropped.roll(width // 2, dims=-1)).flatten()
        self.keep, self.drop = tuple(mask.nonzero().flatten().to(torch.int32) for mask in (~dropped, dropped))
        self.mapping = torch.empty(heads * width, device=gain.device, dtype=torch.int32)
        self.mapping[self.keep] = torch.arange(self.keep.numel(), device=gain.device, dtype=torch.int32)
        self.mapping[self.drop] = -1 - torch.arange(self.drop.numel(), device=gain.device, dtype=torch.int32)
        self.heads, self.width = heads, width
        self.words = triton.cdiv(self.drop.numel(), 16)
        self.stored_width = self.keep.numel() + self.words

    def pack(self, key):
        if not self.words:
            return key
        batch, heads, tokens, width = key.shape
        if heads != self.heads or width != self.width or key.stride(-1) != 1 or key.dtype != torch.bfloat16:
            raise ValueError("Key tensors require the same finite native BF16 head layout")
        packed = key.new_empty((batch, 1, tokens, self.stored_width))
        tile_t, tile_c = 8, 64
        blocks = triton.cdiv(self.keep.numel(), tile_c) + 1
        with torch.cuda.device(key.device):
            _pack_key[(triton.cdiv(tokens, tile_t), blocks, batch)](
                key.view(torch.uint16), self.keep, self.drop, packed.view(torch.uint16), tokens, self.keep.numel(),
                self.drop.numel(), *key.stride()[:3], width, tile_t, tile_c, triton.next_power_of_2(self.words))
        return packed

    def unpack(self, packed):
        if not self.words:
            return packed
        batch, _, tokens, stride_width = packed.shape
        if stride_width != self.stored_width or packed.stride(-1) != 1 or packed.dtype != torch.bfloat16:
            raise ValueError("Unexpected packed key shape or layout")
        key = packed.new_empty((batch, self.heads, tokens, self.width))
        tile_t = 16
        with torch.cuda.device(packed.device):
            _unpack_key[(triton.cdiv(tokens, tile_t), self.heads, batch)](
                packed.view(torch.uint16), self.mapping, key.view(torch.uint16), tokens, self.keep.numel(),
                packed.stride(0), packed.stride(2), self.heads, self.width, tile_t)
        return key


def update(cache_layer, before, layout, key, value, *args, **kwargs):
    first = not cache_layer.is_initialized
    stored, value = before(layout.pack(key), value, *args, **kwargs)
    return (key.contiguous() if first else layout.unpack(stored)), value


class SignedKeyCache:
    """Use stock DynamicCache length, masks, and eviction on a bit-exact compact K layout."""

    def __init__(self, model):
        if model.training or model.config.model_type != "olmo3":
            raise ValueError("Expected an evaluation OLMo model")
        self.config = model.config
        self.layouts = [KeyLayout(layer.self_attn.k_norm.weight.detach(), self.config.num_key_value_heads,
                                 layer.self_attn.head_dim) for layer in model.model.layers]

    def create(self):
        cache = DynamicCache(config=self.config)
        for layer, layout in zip(cache.layers, self.layouts, strict=True):
            if layout.words:
                layer.update = partial(update, layer, layer.update, layout)
        return cache

    def key_bits(self, cache):
        for layer, layout in zip(cache.layers, self.layouts, strict=True):
            yield layout.unpack(layer.keys)
