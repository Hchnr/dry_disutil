"""Exact BF16 serial split-K on one caller-serialized stream at a time."""

import ctypes

import torch
import triton


class SlotSerialProjectionKernel:
    """Reuse a zeroed int32 semaphore slab; final partitions reset every lock."""

    def __init__(self, binary, device, max_rows, max_width=4096):
        self.device = torch.device(device)
        if torch.cuda.get_device_capability(self.device) != (9, 0):
            raise ValueError("This serial projection backend targets H100")
        self.library = ctypes.CDLL(str(binary))
        self.launch = self.library.olmo3_slot_serial_projection
        self.launch.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 8 + [ctypes.c_void_p]
        self.launch.restype = ctypes.c_int
        slots = triton.cdiv(max_rows, 128) * triton.cdiv(max_width, 128)
        self.workspace = torch.zeros(slots, dtype=torch.int32, device=self.device)

    def project(self, hidden, weight, plan):
        rows = hidden.shape[1]
        width = weight.shape[0]
        if (plan.order != "serial_bf16" or hidden.shape != (1, rows, 4096) or weight.shape != (width, 4096)
                or hidden.dtype != torch.bfloat16 or weight.dtype != hidden.dtype
                or hidden.device != self.device or weight.device != self.device
                or not hidden.is_contiguous() or not weight.is_contiguous()):
            raise ValueError("The registered serial plan requires exact contiguous BF16 projections")
        output = hidden.new_empty((1, rows, width))
        with torch.cuda.device(self.device):
            status = self.launch(hidden.data_ptr(), weight.data_ptr(), output.data_ptr(), self.workspace.data_ptr(),
                                 self.workspace.numel(), rows, width, plan.parts, plan.segment, plan.tile_m,
                                 plan.tile_n, plan.instruction_k, torch.cuda.current_stream(self.device).cuda_stream)
        if status:
            raise RuntimeError(f"Native-order serial split-K returned {status} at shape {rows}x{width}")
        return output
