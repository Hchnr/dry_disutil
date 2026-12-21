"""Replay native BF16 compact Qwen value and output projections during decode."""

from contextlib import ExitStack, contextmanager
from unittest.mock import patch

import torch

from .qwen_gqa_value import CompactBiasedValues
from .value_compact import CompactOutput


class _ProjectionReplay:
    def __init__(self, module, shape, capture_stream):
        self.module = module
        self.eager = module.forward
        self.graph = torch.cuda.CUDAGraph()
        self.calls = 0
        with torch.cuda.stream(capture_stream):
            self.buffer = module.weight.new_zeros(shape)
            for _ in range(2):
                self.eager(self.buffer)
        with torch.cuda.graph(self.graph, stream=capture_stream):
            self.output = self.eager(self.buffer)

    def forward(self, hidden):
        if (hidden.shape != self.buffer.shape or hidden.dtype != self.buffer.dtype
                or hidden.device != self.buffer.device or not hidden.is_contiguous()):
            return self.eager(hidden)
        self.buffer.copy_(hidden)
        self.graph.replay()
        self.calls += 1
        return self.output


class CompactValueDecodeGraphs:
    """Use existing kernels and full logical KV shapes, with one graph per compact projection."""

    @torch.inference_mode()
    def __init__(self, model, batch):
        if model.training or batch <= 0:
            raise ValueError("Expected a CUDA evaluation model and a positive decode batch")
        modules = []
        for block in model.model.layers:
            attn = block.self_attn
            if not isinstance(attn.v_proj, CompactBiasedValues):
                continue
            if not isinstance(attn.o_proj, CompactOutput):
                raise ValueError("Compact V requires its matching O projection")
            if attn.v_proj.weight.device.type != "cuda" or attn.v_proj.weight.device != attn.o_proj.weight.device:
                raise ValueError("Compact values and readout must share a CUDA device")
            modules.extend(((attn.v_proj, model.config.hidden_size),
                            (attn.o_proj, model.config.num_attention_heads * attn.head_dim)))
        self.callers = {device: torch.cuda.current_stream(device)
                        for device in dict.fromkeys(m.weight.device for m, _ in modules)}
        if not self.callers:
            raise ValueError("The checkpoint exposes no compact V/O modules")
        streams = {d: torch.cuda.Stream(device=d) for d in self.callers}
        for d, stream in streams.items():
            stream.wait_stream(self.callers[d])
        self.projections = []
        for layer, width in modules:
            with torch.cuda.device(layer.weight.device):
                self.projections.append(_ProjectionReplay(layer, (batch, 1, width), streams[layer.weight.device]))
        for device, caller in self.callers.items():
            caller.wait_stream(streams[device])
        self.enabled = False

    @property
    def calls(self):
        return sum(p.calls for p in self.projections)

    @contextmanager
    def active(self):
        if self.enabled or any(torch.cuda.current_stream(d) != caller for d, caller in self.callers.items()):
            raise ValueError("Compact value decode must be serialized on the capture device's caller stream")
        if any(p.module.forward != p.eager for p in self.projections):
            raise ValueError("A compact V/O module already has a different active runtime")
        self.enabled = True
        try:
            with ExitStack() as patches:
                for projection in self.projections:
                    patches.enter_context(patch.object(projection.module, "forward", projection.forward))
                yield
        finally:
            self.enabled = False
