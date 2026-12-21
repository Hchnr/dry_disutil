"""Fuse the physical Qwen parent residual and BF16 vocabulary expansion."""

import torch
import triton
import triton.language as tl
from torch import nn
from torch.nn.functional import linear


@triton.jit
def _expand_parent_tail(
    dense, reduced, projection, ids, gains, logical_rows, output,
    exact: tl.constexpr, tail: tl.constexpr, axes: tl.constexpr, logical: tl.constexpr,
    tiles: tl.constexpr, block: tl.constexpr, fused_multiply_add: tl.constexpr,
):
    program = tl.program_id(0)
    row = (program // tiles).to(tl.int64)
    column = (program % tiles) * block + tl.arange(0, block)
    active = column < logical
    physical = tl.load(logical_rows + column, mask=active, other=0)
    is_tail = active & (physical >= exact)
    near = physical - exact
    known = tl.load(dense + row * exact + physical, mask=active & ~is_tail, other=0)
    adjusted = tl.load(reduced + row * tail + near, mask=is_tail, other=0).to(tl.float32)
    for term in tl.static_range(7):
        source = tl.load(ids + 8 * near + term, mask=is_tail, other=0)
        coefficient = tl.load(gains + 8 * near + term, mask=is_tail, other=0).to(tl.float32)
        value = tl.load(projection + row * axes + source, mask=is_tail, other=0).to(tl.float32)
        if fused_multiply_add:
            adjusted = tl.fma(value, coefficient, adjusted)
        else:
            adjusted = adjusted + value * coefficient
    source = tl.load(ids + 8 * near + 7, mask=is_tail, other=0)
    coefficient = tl.load(gains + 8 * near + 7, mask=is_tail, other=0).to(tl.float32)
    basis_value = tl.load(projection + row * axes + source, mask=is_tail & (source < axes), other=0)
    parent_value = tl.load(dense + row * exact + source - axes, mask=is_tail & (source >= axes), other=0)
    last = tl.where(source < axes, basis_value, parent_value).to(tl.float32)
    if fused_multiply_add:
        adjusted = tl.fma(last, coefficient, adjusted)
    else:
        adjusted = adjusted + last * coefficient
    value = tl.where(is_tail, adjusted.to(tl.bfloat16), known)
    tl.store(output + row * logical + column, value, mask=active)


class FusedParentResidualOutput(nn.Module):
    """Apply eight FP32 additions in order, then expose the original logical BF16 logits."""

    def __init__(self, original, fused_multiply_add=True):
        super().__init__()
        self.original = original
        self.fused_multiply_add = fused_multiply_add

    @property
    def weight(self):
        return self.original.weight

    def forward(self, hidden):
        parent = self.original
        if not hidden.is_cuda or hidden.dtype != torch.bfloat16:
            return parent(hidden)
        dense = linear(hidden, parent.weight)
        projection = linear(hidden, parent.directions)
        reduced = linear(linear(hidden, parent.basis), parent.coefficients)
        logical = parent.logical_rows.numel()
        output = dense.new_empty((*hidden.shape[:-1], logical))
        rows = dense.numel() // dense.size(-1)
        if rows:
            block = 256
            tiles = triton.cdiv(logical, block)
            _expand_parent_tail[(tiles * rows,)](
                dense, reduced, projection, parent.indices, parent.correction, parent.logical_rows, output,
                dense.size(-1), reduced.size(-1), projection.size(-1), logical, tiles, block,
                self.fused_multiply_add, enable_fp_fusion=False,
            )
        return output
