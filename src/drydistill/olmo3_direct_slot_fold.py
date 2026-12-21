"""Fold split-K in the native-order compact restore, avoiding thin BF16 materialization."""

import ctypes
from dataclasses import dataclass

import torch
import triton
import triton.language as tl

from .olmo3_bounded_slot_projection import BoundedSlotProjectionKernel
from .olmo3_rank8_slot_prefill import Rank8SlotPrefillRotary, _RankPair

ORDER = {"fp32_forward": 0, "serial_bf16": 1, "bf16_parts": 2}


@dataclass(frozen=True)
class FoldInput:
    data: torch.Tensor
    pitch: int
    parts: int = 0
    order: int = 0


@triton.jit
def _square_hidden(hidden, square, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    value = tl.load(hidden + i).to(tl.float32)
    tl.store(square + i, value * value)


class PartialSlotProjectionKernel(BoundedSlotProjectionKernel):
    """Publish FP32 partial planes into an already reserved single-stream slab."""

    def stage(self, hidden, weight, plan, offset):
        rows, depth = hidden.shape[1:]
        cols = weight.shape[0]
        pitch = triton.cdiv(cols, 8) * 8
        size = rows * pitch * plan.parts
        part = self.workspace.narrow(0, offset, size)
        with torch.cuda.device(self.device):
            state = self.launch(hidden.data_ptr(), weight.data_ptr(), part.data_ptr(), rows, cols, pitch, depth,
                                plan.parts, plan.segment, plan.tile_m, plan.tile_n, plan.instruction_k,
                                torch.cuda.current_stream(self.device).cuda_stream)
        if state:
            raise RuntimeError(f"The registered partial projection failed with CUDA status {state}")
        return FoldInput(part, pitch, plan.parts, ORDER[plan.order])


class DirectSlotFold:
    """Run compact rank repair and the same ATen-order Hopper RMS/RoPE on mixed layouts."""

    def __init__(self, binary, original):
        if not original.supported or not original.cooperative:
            raise ValueError("The direct fold requires the qualified H100 CTA path")
        self.device = original.device
        self.library = ctypes.CDLL(str(binary))
        self.launch = self.library.olmo3_slot_direct_fold
        self.launch.argtypes = [ctypes.c_void_p] * 12 + [ctypes.c_int] * 13 + [ctypes.c_float] * 2 + [ctypes.c_void_p]
        self.launch.restype = ctypes.c_int

    def __call__(self, sides, inverse, diagonal, gains, outputs, position, slots, keep, eps):
        cos, sin = position
        arrays = (*(s.data for s in sides), *inverse, *diagonal, *gains, *outputs, cos, sin)
        status = self.launch(
            *(x.data_ptr() for x in arrays), outputs[0].shape[1], *(s.pitch for s in sides),
            *(s.parts for s in sides), *(s.order for s in sides), *keep, *slots, cos.stride(1), sin.stride(1),
            *eps, torch.cuda.current_stream(self.device).cuda_stream,
        )
        if status:
            raise RuntimeError(f"Direct split-K fold/RMS/RoPE returned CUDA status {status}")


class _DirectPair(_RankPair):
    def __init__(self, attention, kernel, fused, dispatch):
        super().__init__(attention, kernel)
        self.fused = fused
        self.dispatch = dispatch
        self.direct_pairs = self.direct_sides = 0

    def normalized(self, hidden):
        if not self.kernel.uses(hidden, self.position):
            return super().normalized(hidden)
        sides = self.dispatch.staged(hidden, self.weights)
        if sides is None:
            return super().normalized(hidden)
        square = torch.empty_like(hidden, dtype=torch.float32)
        block = 512
        _square_hidden[(hidden.numel() // block,)](hidden, square, block, enable_fp_fusion=False)
        diagonal = tuple(square @ d for d in self.diagonal)
        output = tuple(torch.empty_like(hidden) for _ in sides)
        self.fused(sides, self.inverse, diagonal, self.gain, output, self.position, self.slots, self.active, self.eps)
        self.rotated = output
        self.calls += 1
        self.fused_calls += 1
        self.direct_pairs += 1
        self.direct_sides += sum(s.parts != 0 for s in sides)
        return output


class DirectRank8SlotPrefillRotary(Rank8SlotPrefillRotary):
    """Install a per-shape direct fold where a bounded registered plan permits one."""

    @torch.inference_mode()
    def __init__(self, model, kernel, fused, dispatch):
        if (not kernel.supported or not kernel.cooperative or model.training or model.device != kernel.device
                or model.config.model_type != "olmo3" or fused.device != kernel.device):
            raise ValueError("Expected the admitted H100 resident OLMo 3 compact prefill")
        self.attentions = [block.self_attn for block in model.model.layers]
        self.pairs = [_DirectPair(attention, kernel, fused, dispatch) for attention in self.attentions]
        self.stream = torch.cuda.current_stream(model.device)
        self.running = False
        self.resident_extra_bytes = sum(
            t.numel() * t.element_size() for p in self.pairs for t in (*p.diagonal, *p.inverse, *p.gain)
        )

    @property
    def direct_counts(self):
        return tuple(sum(getattr(pair, name) for pair in self.pairs) for name in ("direct_pairs", "direct_sides"))
