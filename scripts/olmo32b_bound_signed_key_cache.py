"""Reuse the signed append kernel's validated launch specialization."""

import torch
import triton
from olmo32b_fused_signed_key_cache import FusedLayer, FusedSignedKeyCache, _append_and_restore
from transformers.cache_utils import DynamicCache


class BoundSignedLayer(FusedLayer):
    """Reuse the compiled launcher within one bounded request and stable input layout."""

    def seal(self, key, value):
        result = super().seal(key, value)
        self.key_words = self.packed.view(torch.uint16)
        self.value_words = self.values.view(torch.uint16)
        self.layouts = {}
        self.bound_launches = 0
        return result

    def append(self, key, value):
        device = key.device
        if torch.cuda.current_device() != device.index or key.data_ptr() % 16 or value.data_ptr() % 16:
            return super().append(key, value)
        batch, heads, _, width = key.shape
        past = self.published_keys.shape[2]
        full = past + 1
        output = key.new_empty((batch, heads, full, width))
        layout, tile = self.layout, 32
        kept, dropped = layout.keep.numel(), layout.drop.numel()
        programs = max(heads, triton.cdiv(kept, width) + 1)
        grid = (triton.cdiv(full, tile) + 1, programs, batch)
        strides = key.stride(0), key.stride(1), value.stride(0), value.stride(1)
        spec = grid, strides
        args = (self.key_words, layout.mapping, layout.keep, layout.drop, key.view(torch.uint16),
                value.view(torch.uint16), self.value_words, output.view(torch.uint16), past, self.slot,
                kept, dropped, *strides, self.packed.stride(0), self.values.stride(0), self.values.stride(1),
                heads, width, tile, triton.next_power_of_2(layout.words))
        if spec in self.layouts:
            self.layouts[spec](*args, stream=torch.cuda.current_stream(device).cuda_stream)
            self.bound_launches += 1
        else:
            kernel = _append_and_restore[grid](*args, num_warps=4)
            self.layouts[spec] = kernel[grid]
        start = self.slot - past
        self.slot += 1
        attended = self.values[:, :, start:self.slot]
        if self.window is not None:
            self.layer.cumulative_length += 1
            start = max(start, self.slot - self.window + 1)
        self.publish(start, self.slot)
        self.appends += 1
        return output, attended

    def fallback(self, key, value, *args, **kwargs):
        result = super().fallback(key, value, *args, **kwargs)
        if hasattr(self, "layouts"):
            del self.layouts, self.key_words, self.value_words
        return result


class BoundSignedKeyCache(FusedSignedKeyCache):
    """Opt into the measured Triton 3.6 launcher within the native dynamic cache."""

    def create(self, prefix_length, continuation):
        if prefix_length < 1 or continuation < 1:
            raise ValueError("Use positive prefix and continuation lengths")
        if triton.__version__ != "3.6.0":
            raise ValueError("The bound compiled-launch signature has been verified with Triton 3.6.0")
        cache = DynamicCache(config=self.config)
        for layer, layout in zip(cache.layers, self.layouts, strict=True):
            if layout.words:
                layer.update = BoundSignedLayer(layer, layout, prefix_length, continuation)
        return cache
