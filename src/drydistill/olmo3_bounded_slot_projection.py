"""Run registered exact slot projections with a fixed FP32 workspace budget."""

import torch
import triton

from .olmo3_slot_projection_dispatch import SlotProjectionKernel, _ordered_fold


class BoundedSlotProjectionKernel(SlotProjectionKernel):
    """Split independent output rows while keeping the registered K reduction intact."""

    def __init__(self, binary, device, workspace_bytes):
        super().__init__(binary, device)
        if workspace_bytes < 1 or workspace_bytes % 4:
            raise ValueError("The FP32 workspace budget must be a positive multiple of four bytes")
        self.workspace_bytes = workspace_bytes

    def slab_rows(self, rows, width, plan):
        pitch = triton.cdiv(width, 8) * 8
        fits = self.workspace_bytes // (plan.parts * pitch * 4)
        if rows <= fits:
            return rows
        aligned = fits // plan.tile_m * plan.tile_m
        if not aligned:
            raise ValueError("The workspace budget cannot hold one registered row tile")
        return aligned

    def workspace_elements(self, rows, width, plan):
        return self.slab_rows(rows, width, plan) * triton.cdiv(width, 8) * 8 * plan.parts

    def reserve(self, elements):
        if elements * 4 > self.workspace_bytes:
            raise ValueError("Projection workspace exceeds its fixed budget")
        super().reserve(elements)

    def project(self, hidden, weight, plan):
        if hidden.ndim != 3 or hidden.shape[0] != 1 or not hidden.is_contiguous():
            raise ValueError("Bounded projections require contiguous single-request prefill")
        rows, depth = hidden.shape[-2:]
        width = weight.shape[0]
        slab = self.slab_rows(rows, width, plan)
        if slab == rows:
            return super().project(hidden, weight, plan)
        pitch = triton.cdiv(width, 8) * 8
        self.reserve(slab * pitch * plan.parts)
        output = hidden.new_empty((1, rows, width))
        with torch.cuda.device(self.device):
            stream = torch.cuda.current_stream(self.device).cuda_stream
            for start in range(0, rows, slab):
                count = min(slab, rows - start)
                input_rows = hidden.narrow(1, start, count)
                output_rows = output.narrow(1, start, count)
                status = self.launch(input_rows.data_ptr(), weight.data_ptr(), self.workspace.data_ptr(),
                                     count, width, pitch, depth, plan.parts, plan.segment, plan.tile_m,
                                     plan.tile_n, plan.instruction_k, stream)
                if status:
                    raise RuntimeError(f"Fixed split-K rejected a {count}-row workspace slab: {status}")
                _ordered_fold[(triton.cdiv(count * width, 256),)](
                    self.workspace, output_rows, count, width, pitch, plan.parts, plan.order, 256,
                    enable_fp_fusion=False,
                )
        return output
