"""Batch-one Qwen input lookup with a fixed-shape native BF16 reconstruction."""

import torch
import triton
import triton.language as tl
from torch import nn
from torch.nn.functional import linear


@triton.jit
def _lookup_factors(token, logical_rows, coefficients, out, exact: tl.constexpr, rank: tl.constexpr, block: tl.constexpr):
    token_id = tl.load(token)
    physical = tl.load(logical_rows + token_id)
    dim = tl.arange(0, block)
    value = tl.load(coefficients + (physical - exact) * rank + dim, mask=(physical >= exact) & (dim < rank), other=0)
    tl.store(out + dim, value, mask=dim < rank)


@triton.jit
def _write_input(token, logical_rows, exact_rows, restored, out, exact: tl.constexpr, width: tl.constexpr, block: tl.constexpr):
    token_id = tl.load(token)
    physical = tl.load(logical_rows + token_id)
    dim = tl.program_id(0) * block + tl.arange(0, block)
    is_exact = physical < exact
    a = tl.load(exact_rows + physical * width + dim, mask=is_exact & (dim < width), other=0)
    b = tl.load(restored + dim, mask=~is_exact & (dim < width), other=0)
    tl.store(out + dim, tl.where(is_exact, a, b), mask=dim < width)


class FusedSingleTokenParentInput(nn.Module):
    """Avoid a host-visible sparse size while keeping the native GEMM and prefill."""

    def __init__(self, original):
        super().__init__()
        self.original = original
        self.width = original.weight.size(1)
        self.rank = original.basis.size(0)
        self.exact = original.weight.size(0)
        if (original.weight.dtype != torch.bfloat16 or original.basis.dtype != torch.bfloat16
                or original.coefficients.dtype != torch.bfloat16 or original.logical_rows.dtype != torch.long
                or not all(x.is_contiguous() for x in (original.logical_rows, original.weight, original.coefficients))):
            raise ValueError("Expected the loaded contiguous BF16 input vocabulary and its unchanged logical mapping")

    @property
    def weight(self):
        return self.original.weight

    def forward(self, input_ids):
        module = self.original
        if input_ids.shape != (1, 1) or not input_ids.is_cuda or self.training:
            return module(input_ids)
        factors = module.coefficients.new_empty((1, self.rank))
        _lookup_factors[(1,)](input_ids, module.logical_rows, module.coefficients, factors, self.exact, self.rank,
                              triton.next_power_of_2(self.rank), num_warps=1)
        # The factor row, weight transpose, precision and output shape match the native low-rank input.
        restored = linear(factors, module.basis.T)
        result = module.weight.new_empty((1, 1, self.width))
        block = 256
        _write_input[(triton.cdiv(self.width, block),)](input_ids, module.logical_rows, module.weight, restored, result,
                                                        self.exact, self.width, block, num_warps=4)
        return result
