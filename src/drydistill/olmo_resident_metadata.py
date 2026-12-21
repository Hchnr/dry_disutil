"""Reuse immutable attention arguments on each resident OLMo decoder device."""

from collections import Counter
from contextlib import ExitStack, contextmanager

import torch


class ResidentAttentionCopies:
    """Use a single copy per input tensor and device within one serialized model forward."""

    def __init__(self, model):
        self.model = model
        self.layers = model.model.layers
        self.devices = [layer.self_attn.q_proj.weight.device for layer in self.layers]
        if model.training or not all(device.type == "cuda" for device in self.devices):
            raise ValueError("Resident attention argument reuse requires a resident CUDA evaluation model")
        self.running = False

    @contextmanager
    def active(self, *, reuse=True, trace=False):
        if not torch.is_inference_mode_enabled() or self.running:
            raise ValueError("Reuse requires a single serialized inference-mode context")
        cache = {}
        tally = Counter()

        def clear(*_):
            cache.clear()

        def copy(value, target, name):
            if not isinstance(value, torch.Tensor) or value.device == target:
                return value
            key = (target, id(value))
            existing = cache.get(key)
            if trace:
                count = value.numel() * value.element_size()
                tally[f"requested_{name}_bytes"] += count
                if existing is None:
                    tally[f"unique_{name}_bytes"] += count
            if existing is None:
                result = value.to(target) if reuse else value
                # Retain the source itself so an object's id cannot be reused inside the forward.
                cache[key] = (value, result)
                return result
            return existing[1]

        def layer_entry(device):
            def prepare(_module, args, kwargs):
                hidden = args[0] if args else kwargs.get("hidden_states")
                if hidden is None or hidden.size(-2) <= 1:
                    return None
                for name in ("attention_mask", "position_ids"):
                    if name in kwargs:
                        kwargs[name] = copy(kwargs[name], device, name)
                rotary = kwargs.get("position_embeddings")
                if isinstance(rotary, tuple) and len(rotary) == 2:
                    kwargs["position_embeddings"] = tuple(copy(x, device, "rotary") for x in rotary)
                return args, kwargs
            return prepare

        self.running = True
        try:
            with ExitStack() as hooks:
                hooks.callback(self.model.model.register_forward_pre_hook(clear).remove)
                hooks.callback(self.model.model.register_forward_hook(clear, always_call=True).remove)
                for layer, device in zip(self.layers, self.devices, strict=True):
                    hooks.callback(layer.register_forward_pre_hook(layer_entry(device), with_kwargs=True).remove)
                yield tally
        finally:
            clear()
            self.running = False
