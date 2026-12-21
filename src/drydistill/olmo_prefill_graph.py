"""Capture ordinary OLMo prefill once for a fixed unpadded input shape."""

from copy import copy

import torch
from transformers.cache_utils import DynamicCache

from .olmo_rope import olmo_layer_rope


class FixedOlmoPrefill:
    """Return a fresh native dynamic cache rather than leaking graph-owned state."""

    @torch.inference_mode()
    def __init__(self, model, example):
        device = model.device
        if (model.training or model.config.model_type != "olmo3" or device.type != "cuda"
                or example.ndim != 2 or example.shape[-1] < 2 or example.device != device
                or example.dtype != torch.long):
            raise ValueError("Expected evaluation OLMo3 and fixed-length unpadded CUDA tokens")
        self.model = model
        self.device = device
        self.caller = torch.cuda.current_stream(device)
        self.buffer = example.clone()
        worker = torch.cuda.Stream(device=device)
        worker.wait_stream(self.caller)
        self.graph = torch.cuda.CUDAGraph()
        cache = DynamicCache(config=model.config)
        with olmo_layer_rope(model, enabled=True):
            with torch.cuda.stream(worker):
                # Sliding cache initialization normally transfers a CPU scalar on first use.
                empty = torch.empty(0, device=device, dtype=model.dtype)
                for layer in cache.layers:
                    layer.lazy_initialization(empty, empty)
                model(self.buffer, use_cache=True, logits_to_keep=1)
            with torch.cuda.graph(self.graph, stream=worker):
                self.output = model(self.buffer, past_key_values=cache, use_cache=True, logits_to_keep=1)
        self.caller.wait_stream(worker)
        if not isinstance(self.output.past_key_values, DynamicCache):
            raise ValueError("The captured output must contain the native dynamic cache")

    @torch.inference_mode()
    def _replay(self, tokens):
        if (tokens.shape != self.buffer.shape or tokens.device != self.device or tokens.dtype != torch.long
                or torch.cuda.current_stream(self.device) != self.caller):
            raise ValueError("Reuse the captured shape, CUDA stream and token dtype")
        self.buffer.copy_(tokens)
        self.graph.replay()

    @torch.inference_mode()
    def _lease(self):
        original = self.output.past_key_values
        cache = copy(original)
        cache.layers = [copy(layer) for layer in original.layers]
        for source, result in zip(original.layers, cache.layers, strict=True):
            result.keys = source.keys.clone()
            result.values = source.values.clone()
        return self.output.logits.clone(), cache

    @torch.inference_mode()
    def __call__(self, tokens):
        self._replay(tokens)
        return self._lease()
