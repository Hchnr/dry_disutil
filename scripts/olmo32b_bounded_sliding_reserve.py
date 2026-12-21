"""Keep the extra storage of a signed sliding cache independent of generation quota."""

import torch
from olmo32b_fused_signed_key_cache import FusedLayer, FusedSignedKeyCache
from transformers.cache_utils import DynamicCache


class RebasedSlidingLayer(FusedLayer):
    """Move the remaining contiguous window to fresh backing at a chunk boundary."""

    def __init__(self, layer, layout, prefix_length, continuation, span):
        if not layer.is_sliding or span < 1:
            raise ValueError("A bounded reserve requires a sliding layer and a positive append span")
        super().__init__(layer, layout, prefix_length, min(continuation, span))
        self.total_continuation = continuation
        self.span = span
        self.rebases = 0
        self.rebase_bytes = 0

    def rebase(self):
        live = self.published_keys.shape[2]
        self.capacity = live + min(self.span, self.total_continuation - self.appends)
        self.packed, self.values = (
            tensor.new_empty((*tensor.shape[:2], self.capacity, tensor.shape[-1]))
            for tensor in (self.published_keys, self.published_values)
        )
        self.packed[:, :, :live].copy_(self.published_keys)
        self.values[:, :, :live].copy_(self.published_values)
        self.slot = live
        self.publish(0, live)
        self.rebases += 1
        self.rebase_bytes += sum(t.numel() * t.element_size() for t in (self.published_keys, self.published_values))

    def append(self, key, value):
        result = super().append(key, value)
        if self.appends == self.total_continuation:
            self.enabled = False
        elif self.slot == self.capacity:
            # The returned V view still points at the old allocation, which the
            # caller reads for this step. Never overwrite that live storage.
            self.rebase()
        return result


class BoundedSlidingSignedKeyCache(FusedSignedKeyCache):
    """Use the full advertised reserve only in the model's full-attention layers."""

    def create(self, prefix_length, continuation, *, span):
        if prefix_length < 1 or continuation < 1 or span < 1:
            raise ValueError("Expected a positive prompt length, continuation quota and physical span")
        cache = DynamicCache(config=self.config)
        for layer, layout in zip(cache.layers, self.layouts, strict=True):
            if not layout.words:
                continue
            if layer.is_sliding:
                layer.update = RebasedSlidingLayer(layer, layout, prefix_length, continuation, span)
            else:
                layer.update = FusedLayer(layer, layout, prefix_length, continuation)
        return cache
