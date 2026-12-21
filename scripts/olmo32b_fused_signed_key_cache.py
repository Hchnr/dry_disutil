"""Append an exact signed-key cache and restore SDPA's dense K in one launch."""

from functools import partial

import torch
import triton
import triton.language as tl
from olmo32b_exact_signed_key_cache import SignedKeyCache, update
from transformers.cache_utils import DynamicCache


@triton.jit
def _write_current(packed, keep, drop, key, value, value_backing, kept, dropped, slot, batch, part,
                   key_b, key_h, val_b, val_h, target_kb, target_vb, target_vh,
                   HEADS: tl.constexpr, WIDTH: tl.constexpr, WORDS: tl.constexpr):
    row = batch * target_kb + slot * (kept + tl.cdiv(dropped, 16))
    if part * WIDTH < kept:
        i = part * WIDTH + tl.arange(0, WIDTH)
        col = tl.load(keep + i, i < kept, other=0)
        data = tl.load(key + batch * key_b + (col // WIDTH) * key_h + col % WIDTH, i < kept, other=0)
        tl.store(packed + row + i, data, i < kept)
    else:
        words = tl.arange(0, WORDS)
        shifts = tl.arange(0, 16)
        j = words[:, None] * 16 + shifts[None, :]
        zero_col = tl.load(drop + j, j < dropped, other=0)
        zeros = tl.load(key + batch * key_b + (zero_col // WIDTH) * key_h + zero_col % WIDTH,
                        j < dropped, other=0)
        bits = (zeros.to(tl.uint32) >> 15) << shifts[None, :]
        signs = tl.sum(bits, 1).to(tl.uint16)
        tl.store(packed + row + kept + words, signs, words * 16 < dropped)
    if part < HEADS:
        channel = tl.arange(0, WIDTH)
        raw = tl.load(value + batch * val_b + part * val_h + channel)
        tl.store(value_backing + batch * target_vb + part * target_vh + slot * WIDTH + channel, raw)


@triton.jit(do_not_specialize=["past", "slot", "kept", "dropped"])
def _append_and_restore(packed, mapping, keep, drop, key, value, value_backing, output,
                        past, slot, kept, dropped, key_b, key_h, val_b, val_h,
                        target_kb, target_vb, target_vh, HEADS: tl.constexpr, WIDTH: tl.constexpr,
                        TOKENS: tl.constexpr, WORDS: tl.constexpr):
    block, part, batch = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    length = past + 1
    if block == tl.cdiv(length, TOKENS):
        if part < tl.cdiv(kept, WIDTH) + 1:
            _write_current(packed, keep, drop, key, value, value_backing, kept, dropped, slot, batch, part,
                           key_b, key_h, val_b, val_h, target_kb, target_vb, target_vh, HEADS, WIDTH, WORDS)
        elif part < HEADS:
            c = tl.arange(0, WIDTH)
            raw = tl.load(value + batch * val_b + part * val_h + c)
            tl.store(value_backing + batch * target_vb + part * target_vh + slot * WIDTH + c, raw)
    elif part < HEADS:
        t = block * TOKENS + tl.arange(0, TOKENS)
        c = tl.arange(0, WIDTH)
        code = tl.load(mapping + part * WIDTH + c)
        missing = tl.maximum(-code - 1, 0)
        where = tl.where(code < 0, kept + missing // 16, code)
        packed_width = kept + tl.cdiv(dropped, 16)
        source = packed + batch * target_kb + (slot - past + t[:, None]) * packed_width + where[None, :]
        word = tl.load(source, t[:, None] < past, other=0)
        sign = (((word.to(tl.uint32) >> (missing % 16)[None, :]) & 1) << 15).to(tl.uint16)
        old = tl.where(code[None, :] < 0, sign, word)
        if block == past // TOKENS:
            current = tl.load(key + batch * key_b + part * key_h + c)
            result = tl.where(t[:, None] == past, current[None, :], old)
        else:
            result = old
        destination = ((batch * HEADS + part) * length + t[:, None]) * WIDTH + c[None, :]
        tl.store(output + destination, result, t[:, None] < length)


class FusedLayer:
    """Reserve an explicitly bounded continuation, and safely fall back on other calls."""

    def __init__(self, layer, layout, prefix_length, continuation):
        self.layer, self.layout = layer, layout
        self.reference = partial(update, layer, layer.update, layout)
        self.prefix_length, self.continuation = prefix_length, continuation
        self.window = layer.sliding_window if layer.is_sliding else None
        self.enabled = True
        self.appends = 0

    def seal(self, key, value):
        batch, heads, length, width = key.shape
        self.layer.lazy_initialization(key, value)
        keep = min(length, self.window - 1) if self.window is not None else length
        capacity = keep + self.continuation
        packed = self.layout.pack(key[:, :, length - keep:])
        self.packed = key.new_empty((batch, 1, capacity, self.layout.stored_width))
        self.values = value.new_empty((batch, heads, capacity, width))
        self.packed[:, :, :keep].copy_(packed)
        self.values[:, :, :keep].copy_(value[:, :, length - keep:])
        self.slot, self.capacity = keep, capacity
        if self.window is not None:
            self.layer.cumulative_length = length
        self.publish(0, keep)
        return key.contiguous(), value.contiguous()

    def publish(self, start, end):
        self.published_keys = self.layer.keys = self.packed[:, :, start:end]
        self.published_values = self.layer.values = self.values[:, :, start:end]

    def append(self, key, value):
        batch, heads, _, width = key.shape
        past = self.published_keys.shape[2]
        full = past + 1
        output = key.new_empty((batch, heads, full, width))
        layout, tile = self.layout, 32
        kept, dropped = layout.keep.numel(), layout.drop.numel()
        programs = max(heads, triton.cdiv(kept, width) + 1)
        with torch.cuda.device(key.device):
            _append_and_restore[(triton.cdiv(full, tile) + 1, programs, batch)](
                self.packed.view(torch.uint16), layout.mapping, layout.keep, layout.drop,
                key.view(torch.uint16), value.view(torch.uint16), self.values.view(torch.uint16), output.view(torch.uint16),
                past, self.slot, kept, dropped, key.stride(0), key.stride(1), value.stride(0), value.stride(1),
                self.packed.stride(0), self.values.stride(0), self.values.stride(1), heads, width, tile,
                triton.next_power_of_2(layout.words), num_warps=4)
        start = self.slot - past
        self.slot += 1
        attended = self.values[:, :, start:self.slot]
        if self.window is not None:
            self.layer.cumulative_length += 1
            start = max(start, self.slot - self.window + 1)
        self.publish(start, self.slot)
        self.appends += 1
        return output, attended

    def supports(self, key, value):
        return (key.is_cuda and key.dtype == value.dtype == torch.bfloat16 and key.shape == value.shape
                and key.device == value.device and key.stride(-1) == value.stride(-1) == 1
                and key.shape[1] == self.layout.heads and key.shape[-1] == self.layout.width)

    def fallback(self, key, value, *args, **kwargs):
        self.enabled = False
        result = self.reference(key, value, *args, **kwargs)
        if hasattr(self, "packed"):
            del self.packed, self.values, self.published_keys, self.published_values
        return result

    def __call__(self, key, value, *args, **kwargs):
        if not self.enabled or not self.supports(key, value):
            return self.fallback(key, value, *args, **kwargs)
        if not self.layer.is_initialized:
            if key.shape[2] == self.prefix_length:
                return self.seal(key, value)
        elif (hasattr(self, "packed") and key.shape[2] == 1 and self.slot < self.capacity
              and self.layer.keys is self.published_keys
              and self.layer.values is self.published_values and key.device == self.packed.device
              and key.shape[0] == self.packed.shape[0]):
            return self.append(key, value)
        return self.fallback(key, value, *args, **kwargs)


class FusedSignedKeyCache(SignedKeyCache):
    """Use the native cache object, but bind single-token appends to the fused CUDA operation."""

    @classmethod
    def from_signed(cls, source):
        result = object.__new__(cls)
        result.config, result.layouts = source.config, source.layouts
        return result

    def create(self, prefix_length, continuation):
        if prefix_length < 1 or continuation < 1:
            raise ValueError("Use positive prefix and continuation lengths")
        cache = DynamicCache(config=self.config)
        for layer, layout in zip(cache.layers, self.layouts, strict=True):
            if layout.words:
                layer.update = FusedLayer(layer, layout, prefix_length, continuation)
        return cache
