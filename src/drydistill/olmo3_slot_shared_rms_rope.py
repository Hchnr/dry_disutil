"""Preserve native OLMo 3 Q/K RMS and RoPE while removing global scratch passes."""

import ctypes

import torch

from . import olmo3_slot_prefill_rotary as original
from .olmo3_b2_prefill_short_terms import _square_prefill_inputs
from .olmo3_dense_slot_rotary import _DensePair


class SharedRMSRoPE:
    """Launch one Hopper kernel for both Q/K RMS and rotary writeback."""

    ATEN_BUILD = "2.12.0a0+0291f960b6.nv26.04.48445190"

    def __init__(self, binary, device, *, cooperative=False):
        self.device = torch.device(device)
        self.cooperative = cooperative
        self.supported = (torch.__version__ == self.ATEN_BUILD
                          and torch.cuda.get_device_capability(self.device) == (9, 0))
        self.library = ctypes.CDLL(str(binary))
        self.launch = self.library.olmo3_slot_shared_rms_rope
        self.launch.argtypes = ([ctypes.c_void_p] * 14 + [ctypes.c_int] * 7
                                + [ctypes.c_float] * 2 + [ctypes.c_int, ctypes.c_void_p])
        self.launch.restype = ctypes.c_int

    def uses(self, hidden, position):
        return (position is not None and self.supported and hidden.shape[1] >= 16
                and all(x.stride(1) >= original.HEAD_DIM for x in position))

    def __call__(self, thin, inverse, rank, diagonal, gain, out, position, slots, epsilon, *, dense):
        cos, sin = position
        buffers = (*thin, *inverse, *rank, *diagonal, *gain, *out, cos, sin)
        pointers = [None if tensor is None else tensor.data_ptr() for tensor in buffers]
        status = self.launch(
            *pointers, thin[0].shape[1], thin[0].shape[-1], thin[1].shape[-1], *slots,
            cos.stride(1), sin.stride(1), *epsilon, int(dense) + 2 * int(self.cooperative),
            torch.cuda.current_stream(self.device).cuda_stream,
        )
        if status:
            raise RuntimeError(f"Fused RMS/RoPE kernel launch failed with CUDA status {status}")


class _SharedCompactPair(original._SlotPair):
    def __init__(self, attention, kernel):
        super().__init__(attention)
        self.kernel = kernel
        self.fused_calls = 0

    def normalized(self, hidden):
        if not self.kernel.uses(hidden, self.position):
            return super().normalized(hidden)
        thin = tuple(original.F.linear(hidden, weight) for weight in self.weights)
        strides = tuple(t.shape[-1] for t in thin)
        rows, block = hidden.shape[1], 512
        square = torch.empty_like(hidden, dtype=torch.float32)
        short = tuple(hidden.new_empty((1, rows, original.RANK), dtype=torch.float32) for _ in thin)
        _square_prefill_inputs[(rows, original.WIDTH // block)](
            hidden, *thin, *strides, *self.active, square, *short, original.WIDTH, block, original.RANK,
            enable_fp_fusion=False,
        )
        rank = tuple(x.sum(-1) for x in short)
        diagonal = tuple(square @ d for d in self.diagonal)
        out = tuple(torch.empty_like(hidden) for _ in thin)
        self.kernel(thin, self.inverse, rank, diagonal, self.gain, out, self.position, self.slots, self.eps, dense=False)
        self.rotated = out
        self.calls += 1
        self.fused_calls += 1
        return out


class _SharedDensePair(_DensePair):
    def __init__(self, attention, kernel):
        super().__init__(attention)
        self.kernel = kernel
        self.fused_calls = 0

    def project_q(self, hidden):
        if not self.kernel.uses(hidden, self.position):
            return super().project_q(hidden)
        self.pending = self.normalized_q = self.normalized_k = None
        dense = tuple(project(hidden) for project in self.forwards)
        out = tuple(torch.empty_like(x) for x in dense)
        unused = (None, None)
        self.kernel(dense, unused, unused, unused, self.gain, out, self.position, (-1, -1), self.eps, dense=True)
        self.rotated = out
        self.normalized_q = out[0]
        self.pending = hidden, out[1]
        self.calls += 1
        self.fused_calls += 1
        return out[0]


class SharedSlotPrefillRotary(original.CompactOlmo3SlotPrefillRotary):
    """Use the same one-launch epilogue for compact and dense native prefill."""

    @torch.inference_mode()
    def __init__(self, model, kernel, *, dense):
        if model.training or model.device != kernel.device or model.config.model_type != "olmo3":
            raise ValueError("Expected a matching evaluation OLMo 3 CUDA model")
        pair = _SharedDensePair if dense else _SharedCompactPair
        self.attentions = [block.self_attn for block in model.model.layers]
        self.pairs = [pair(attention, kernel) for attention in self.attentions]
        self.stream = torch.cuda.current_stream(model.device)
        self.running = False
        self.resident_extra_bytes = sum(
            t.numel() * t.element_size() for p in self.pairs
            for t in ((*p.gain, p.identity) if dense else (*p.diagonal, *p.inverse, *p.gain))
        )

    @property
    def fused_calls(self):
        return sum(p.fused_calls for p in self.pairs)
