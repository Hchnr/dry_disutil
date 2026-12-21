"""Replay each compact Q/K pair from one input buffer on its owning CUDA device."""

from contextlib import contextmanager

import torch

from .query_compact import CompactProjection


class _Replay:
    def __init__(self, modules, batch, stream):
        weight = modules[0].weight
        self.forwards = tuple(module.forward for module in modules)
        self.graph = torch.cuda.CUDAGraph()
        self.calls = 0
        with torch.cuda.stream(stream):
            self.buffer = weight.new_zeros((batch, 1, weight.shape[1]))
            for forward in self.forwards:
                forward(self.buffer)
        with torch.cuda.graph(self.graph, stream=stream):
            self.output = tuple(forward(self.buffer) for forward in self.forwards)

    def supports(self, hidden):
        return (hidden.shape == self.buffer.shape and hidden.dtype == self.buffer.dtype
                and hidden.device == self.buffer.device and hidden.is_contiguous())

    def run(self, hidden):
        self.buffer.copy_(hidden)
        self.graph.replay()
        self.calls += 1
        return self.output


class _Pair:
    def __init__(self, modules, batch, stream, shared):
        self.q, self.k = modules
        self.q_forward, self.k_forward = self.q.forward, self.k.forward
        self.shared = shared
        self.replays = ([_Replay(modules, batch, stream)] if shared
                        else [_Replay((m,), batch, stream) for m in modules])
        self.pending = None

    def query(self, hidden):
        self.pending = None
        replay = self.replays[0]
        if not replay.supports(hidden):
            return self.q_forward(hidden)
        output = replay.run(hidden)
        if self.shared:
            self.pending = (hidden, output[1])
        return output[0]

    def key(self, hidden):
        if self.shared:
            expected, self.pending = self.pending, None
            if expected is not None and expected[0] is hidden:
                return expected[1]
            return self.k_forward(hidden)
        replay = self.replays[1]
        return replay.run(hidden)[0] if replay.supports(hidden) else self.k_forward(hidden)


class CompactQKPairGraphs:
    """Optional exact Q/K decode replay on the caller stream of each device."""

    @torch.inference_mode()
    def __init__(self, model, batch, *, shared=True):
        if model.training or model.device.type != "cuda" or batch < 1:
            raise ValueError("Expected an evaluation CUDA model and a positive batch")
        modules = []
        for layer in model.model.layers:
            q, k = layer.self_attn.q_proj, layer.self_attn.k_proj
            if not isinstance(q, CompactProjection) or not isinstance(k, CompactProjection):
                raise ValueError("Each attention layer must have compact Q and K projections")
            if (q.weight.device.type != "cuda" or
                    (q.weight.device, q.weight.dtype, q.weight.shape[1]) !=
                    (k.weight.device, k.weight.dtype, k.weight.shape[1])):
                raise ValueError("Q and K must share the CUDA input device, dtype and width")
            modules.append((q, k))
        self.callers = {device: torch.cuda.current_stream(device) for device in
                        dict.fromkeys(q.weight.device for q, _ in modules)}
        streams = {device: torch.cuda.Stream(device=device) for device in self.callers}
        for device, stream in streams.items():
            stream.wait_stream(self.callers[device])
        self.pairs = []
        for q, k in modules:
            device = q.weight.device
            with torch.cuda.device(device):
                self.pairs.append(_Pair((q, k), batch, streams[device], shared))
        for device, caller in self.callers.items():
            caller.wait_stream(streams[device])
        self.enabled = False

    @property
    def replays(self):
        return sum(graph.calls for pair in self.pairs for graph in pair.replays)

    @contextmanager
    def active(self):
        """Keep graph-owned outputs within this serialized native model call."""
        if self.enabled or any(torch.cuda.current_stream(device) != caller for device, caller in self.callers.items()):
            raise ValueError("Replay must use the original CUDA stream on each device and cannot be nested")
        if any(pair.q.forward != pair.q_forward or pair.k.forward != pair.k_forward for pair in self.pairs):
            raise ValueError("Projection methods already have an active runtime")
        self.enabled = True
        try:
            for pair in self.pairs:
                pair.q.forward, pair.k.forward = pair.query, pair.key
            yield
        finally:
            for pair in self.pairs:
                pair.q.forward, pair.k.forward = pair.q_forward, pair.k_forward
                pair.pending = None
            self.enabled = False
