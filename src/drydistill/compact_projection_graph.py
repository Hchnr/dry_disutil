"""Replay the exact eager compact projection on a batch-one decode shape."""

from contextlib import contextmanager

import torch

from .query_compact import CompactProjection


class _ProjectionReplay:
    @torch.inference_mode()
    def __init__(self, projection, stream):
        self.module = projection
        self.forward = projection.forward
        self.input = projection.weight.new_zeros((1, 1, projection.weight.shape[1]))
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.stream(stream):
            self.forward(self.input)
        with torch.cuda.graph(self.graph, stream=stream):
            self.output = self.forward(self.input)

    def __call__(self, hidden):
        if (hidden.shape != self.input.shape or hidden.device != self.input.device
                or hidden.dtype != self.input.dtype or not hidden.is_contiguous()):
            return self.forward(hidden)
        self.input.copy_(hidden)
        self.graph.replay()
        return self.output


class CompactProjectionGraphs:
    """Switch only Q/K projections while retaining native prefill, attention and cache."""

    @torch.inference_mode()
    def __init__(self, model):
        if model.training or model.device.type != "cuda":
            raise ValueError("Compact projection replay requires an evaluation CUDA model")
        self.model = model
        self.device = model.device
        self.caller = torch.cuda.current_stream(self.device)
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(self.caller)
        self.replays = [
            _ProjectionReplay(module, stream)
            for block in model.model.layers
            for module in (block.self_attn.q_proj, block.self_attn.k_proj)
            if isinstance(module, CompactProjection)
        ]
        self.caller.wait_stream(stream)
        if not self.replays:
            raise ValueError("The model has no compact Q/K projections")
        self.enabled = False

    @contextmanager
    def active(self):
        """Use one serialized CUDA stream while these graph-owned outputs are in use."""
        if self.enabled or torch.cuda.current_stream(self.device) != self.caller:
            raise ValueError("The replay context is single-stream and cannot be nested")
        self.enabled = True
        try:
            for replay in self.replays:
                replay.module.forward = replay
            yield
        finally:
            for replay in self.replays:
                replay.module.forward = replay.forward
            self.enabled = False
