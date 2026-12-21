"""Exact parent-residual embedding with sparse positions from the CPU tokenizer."""

import numpy as np
import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from .olmo_vocab_parent import ParentResidualInput


@triton.jit
def _embedded_rows(meta, dense, residual, parents, gain, output, ROWS: tl.constexpr,
                   EXACT: tl.constexpr, WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    token = tl.program_id(0)
    column = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    row = tl.load(meta + token)
    needs = row >= EXACT
    local = row - EXACT
    ordinal = tl.load(meta + ROWS + token, needs, other=0)
    parent = tl.load(parents + local, needs, other=0)
    scale = tl.load(gain + local, needs, other=0).to(tl.float32)
    dense_row = tl.where(needs, parent.to(tl.int64), row)
    anchor = tl.load(dense + dense_row * WIDTH + column, column < WIDTH, other=0)
    delta = tl.load(residual + ordinal * WIDTH + column, needs & (column < WIDTH), other=0)
    reconstruction = (delta.to(tl.float32) + scale * anchor.to(tl.float32)).to(tl.bfloat16)
    tl.store(output + token * WIDTH + column, tl.where(needs, reconstruction, anchor), column < WIDTH)


class ParentSparsePrefill:
    """Keep the original size-dependent GEMM and avoid synchronizing to count GPU indices."""

    @torch.inference_mode()
    def __init__(self, original, shape):
        if not isinstance(original, ParentResidualInput) or original.weight.dtype != torch.bfloat16:
            raise ValueError("Expected the BF16 parent-residual vocabulary input")
        if len(shape) != 2 or min(shape) < 1:
            raise ValueError("Expected fixed (batch, tokens) shape")
        self.original = original
        self.shape = tuple(shape)
        self.exact, self.width = original.weight.shape
        self.device = original.weight.device
        if self.device.type != "cuda":
            raise ValueError("Expected CUDA resident input factors")
        self.stream = torch.cuda.current_stream(self.device)
        self.lookup = original.tail.logical_rows.detach().cpu().numpy().copy()
        rows = self.shape[0] * self.shape[1]
        self.metadata_cpu = torch.zeros((3, rows), dtype=torch.long, pin_memory=True)
        self.metadata_gpu = torch.empty((3, rows), dtype=torch.long, device=self.device)
        self.copy_done = torch.cuda.Event()
        self.pending_copy = False

    @torch.inference_mode()
    def __call__(self, tokens):
        if (tuple(tokens.shape) != self.shape or tokens.device.type != "cpu" or tokens.dtype != torch.long
                or torch.cuda.current_stream(self.device) != self.stream):
            raise ValueError("Expected fixed-shape CPU tokenizer IDs on the runtime stream")
        if self.pending_copy:
            self.copy_done.synchronize()
        packed = self.metadata_cpu.numpy()
        mapped = self.lookup[tokens.numpy().reshape(-1)]
        positions = np.flatnonzero(mapped >= self.exact)
        count = len(positions)
        packed[0] = mapped
        packed[1, positions] = np.arange(count)
        packed[2, :count] = mapped[positions] - self.exact
        self.metadata_gpu.copy_(self.metadata_cpu, non_blocking=True)
        self.copy_done.record()
        self.pending_copy = True

        model = self.original
        tail = model.tail
        if count:
            selected = tail.coefficients.index_select(0, self.metadata_gpu[2, :count])
            residual = F.linear(selected, tail.basis.T)
        else:
            residual = tail.weight  # masked out for each ordinary row
        output = tail.weight.new_empty((*self.shape, self.width))
        block = 512
        _embedded_rows[(mapped.size, triton.cdiv(self.width, block))](
            self.metadata_gpu, tail.weight, residual, model.parents, model.gain, output,
            mapped.size, self.exact, self.width, block, enable_fp_fusion=False,
        )
        return output
