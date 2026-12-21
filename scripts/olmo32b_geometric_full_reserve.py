"""Grow the physical tail of full-attention signed caches as continuations arrive."""

from olmo32b_bounded_sliding_reserve import BoundedSlidingSignedKeyCache, RebasedSlidingLayer
from olmo32b_fused_signed_key_cache import FusedLayer
from transformers.cache_utils import DynamicCache

DEFAULT_FULL_SPAN = 64


class GeometricFullLayer(RebasedSlidingLayer):
    """Keep every attended token and amortize copying with geometric extra capacity."""

    def __init__(self, layer, layout, prefix_length, continuation, initial_span):
        if layer.is_sliding or initial_span < 1:
            raise ValueError("A full-attention cache requires a positive initial append span")
        FusedLayer.__init__(self, layer, layout, prefix_length, min(continuation, initial_span))
        self.total_continuation = continuation
        self.span = initial_span
        self.rebases = 0
        self.rebase_bytes = 0

    def rebase(self):
        self.span = max(self.span, self.appends)
        super().rebase()


class GeometricallyBoundedSignedKeyCache(BoundedSlidingSignedKeyCache):
    """Keep a finite sliding arena and an append-on-demand full-attention arena."""

    def create(self, prefix_length, continuation, *, span, full_span=DEFAULT_FULL_SPAN):
        if min(prefix_length, continuation, span, full_span) < 1:
            raise ValueError("Prompt, continuation and physical spans must be positive")
        cache = DynamicCache(config=self.config)
        for layer, layout in zip(cache.layers, self.layouts, strict=True):
            if layout.words:
                layer_type, step = (RebasedSlidingLayer, span) if layer.is_sliding else (GeometricFullLayer, full_span)
                layer.update = layer_type(layer, layout, prefix_length, continuation, step)
        return cache
