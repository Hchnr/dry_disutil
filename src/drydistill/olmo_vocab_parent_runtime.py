"""Capture the exact B1 lookup of a predictive OLMo input embedding."""

import torch
import triton
import triton.language as tl
from torch import nn
from torch.nn.functional import linear

from .olmo_vocab_parent import ParentResidualInput


@triton.jit
def _read_factors(ids, mapping, table, factors, exact: tl.constexpr, rank: tl.constexpr, block: tl.constexpr):
    row = tl.load(mapping + tl.load(ids))
    local = tl.maximum(row - exact, 0)
    col = tl.arange(0, block)
    values = tl.load(table + local * rank + col, col < rank, 0)
    tl.store(factors + col, values, col < rank)


@triton.jit
def _restore(
    ids, mapping, parents, gains, dense, residual, output, exact: tl.constexpr, width: tl.constexpr, block: tl.constexpr
):
    row = tl.load(mapping + tl.load(ids))
    needs_residual = row >= exact
    local = row - exact
    anchor_row = tl.load(parents + local, needs_residual, 0)
    gain = tl.load(gains + local, needs_residual, 0).to(tl.float32)
    source = tl.where(needs_residual, anchor_row, row)
    col = tl.program_id(0) * block + tl.arange(0, block)
    anchor = tl.load(dense + source * width + col, col < width, 0).to(tl.float32)
    prediction = tl.load(residual + col, col < width, 0).to(tl.float32) + gain * anchor
    tl.store(output + col, tl.where(needs_residual, prediction, anchor), col < width)


class SingleTokenParentResidualInput(nn.Module):
    """Avoid the dynamic index shape while keeping the original BF16 matmul."""

    def __init__(self, original: ParentResidualInput):
        super().__init__()
        if not isinstance(original, ParentResidualInput):
            raise TypeError("Expected an original exact-parent input embedding")
        self.original = original

    @property
    def weight(self):
        return self.original.weight

    def forward(self, input_ids):
        if input_ids.shape != (1, 1) or input_ids.device.type != "cuda":
            return self.original(input_ids)
        original = self.original
        tail = original.tail
        exact, width = self.weight.shape
        rank = tail.coefficients.shape[1]
        factors = torch.empty_like(tail.coefficients[:1])
        _read_factors[(1,)](
            input_ids, tail.logical_rows, tail.coefficients, factors, exact, rank, triton.next_power_of_2(rank)
        )
        residual = linear(factors, tail.basis.T)
        values = residual.new_empty((1, 1, width))
        block = 512
        _restore[(triton.cdiv(width, block),)](
            input_ids, tail.logical_rows, original.parents, original.gain, self.weight, residual, values,
            exact, width, block, enable_fp_fusion=False
        )
        return values
