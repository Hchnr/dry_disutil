"""Opt-in exact reductions for registered compact OLMo 3 slot projections."""

import ctypes
from dataclasses import dataclass

import torch
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _round_bf16(value):
    return tl.inline_asm_elementwise(
        "{ .reg .b16 word; cvt.rn.bf16.f32 word, $1; cvt.f32.bf16 $0, word; }",
        constraints="=f,f", args=[value], dtype=tl.float32, is_pure=True, pack=1,
    )


@triton.jit(do_not_specialize=["rows", "width", "pitch"])
def _ordered_fold(workspace, output, rows, width, pitch,
                  PARTS: tl.constexpr, ORDER: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    live = i < rows * width
    offset = i // width * pitch + i % width
    plane = rows * pitch
    result = tl.load(workspace + offset, live, other=0)
    if ORDER == "serial_bf16" or ORDER == "bf16_parts":
        result = _round_bf16(result)
    for part in tl.static_range(1, PARTS):
        value = tl.load(workspace + part * plane + offset, live, other=0)
        if ORDER == "bf16_parts":
            value = _round_bf16(value)
        result = result + value
        if ORDER == "serial_bf16":
            result = _round_bf16(result)
    tl.store(output + i, result, live)


@dataclass(frozen=True)
class ProjectionPlan:
    parts: int
    segment: int
    tile_m: int
    tile_n: int
    instruction_k: int
    order: str


class SlotProjectionKernel:
    """Allocate a reusable FP32 workspace, folding to the logical BF16 width."""

    def __init__(self, binary, device):
        if torch.cuda.get_device_capability(device) != (9, 0):
            raise ValueError("This projection backend targets H100")
        self.device = device
        self.binary = ctypes.CDLL(str(binary))
        self.launch = self.binary.olmo3_slot_projection
        self.launch.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int] * 9 + [ctypes.c_void_p]
        self.launch.restype = ctypes.c_int
        self.workspace = None

    def reserve(self, elements):
        if self.workspace is None or self.workspace.numel() < elements:
            self.workspace = torch.empty(elements, device=self.device, dtype=torch.float32)

    def project(self, hidden, weight, plan):
        depth = hidden.shape[-1]
        rows = hidden.numel() // depth
        width = weight.shape[0]
        pitch = triton.cdiv(width, 8) * 8
        self.reserve(plan.parts * rows * pitch)
        output = hidden.new_empty((*hidden.shape[:-1], width))
        with torch.cuda.device(self.device):
            status = self.launch(
                hidden.data_ptr(), weight.data_ptr(), self.workspace.data_ptr(), rows, width, pitch, depth,
                plan.parts, plan.segment, plan.tile_m, plan.tile_n, plan.instruction_k,
                torch.cuda.current_stream(self.device).cuda_stream,
            )
            if status:
                raise RuntimeError(f"OLMo fixed split-K projection rejected {rows}x{pitch}x{depth}: {status}")
            _ordered_fold[(triton.cdiv(rows * width, 256),)](
                self.workspace, output, rows, width, pitch, plan.parts, plan.order, 256, enable_fp_fusion=False,
            )
        return output


class SlotProjectionDispatch:
    """Use verified plans for the same weight address and prompt length."""

    def __init__(self, kernel, phases):
        self.kernel = kernel
        self.phases = phases
        self.used = 0

    def linear(self, hidden, weight):
        rows = hidden.shape[1] if hidden.ndim == 3 else -1
        pointer = weight.data_ptr()
        plan = self.phases.get((pointer, rows))
        if (plan is None or hidden.shape != (1, rows, 4096) or hidden.dtype != torch.bfloat16
                or hidden.device != self.kernel.device or not hidden.is_contiguous()):
            return F.linear(hidden, weight)
        self.used += 1
        return self.kernel.project(hidden, weight, plan)
