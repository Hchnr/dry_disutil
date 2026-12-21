"""Fixed-shape two-token Qwen input without a host-visible sparse row count."""

import torch
import triton
import triton.language as tl
from torch import nn
from torch.nn.functional import linear


@triton.jit
def _read_batch_two_factors(token_ids, logical_rows, coefficients, both, mixed,
                            exact: tl.constexpr, rank: tl.constexpr, block: tl.constexpr):
    dim = tl.arange(0, block)
    first = tl.load(logical_rows + tl.load(token_ids))
    second = tl.load(logical_rows + tl.load(token_ids + 1))
    first_low, second_low = first >= exact, second >= exact
    a = tl.load(coefficients + (first - exact) * rank + dim, mask=first_low & (dim < rank), other=0)
    b = tl.load(coefficients + (second - exact) * rank + dim, mask=second_low & (dim < rank), other=0)
    tl.store(both + dim, a, mask=dim < rank)
    tl.store(both + rank + dim, b, mask=dim < rank)
    tl.store(mixed + dim, tl.where(first_low, a, b), mask=dim < rank)


@triton.jit
def _write_batch_two_input(token_ids, logical_rows, exact_weight, both, mixed, out,
                           exact: tl.constexpr, width: tl.constexpr, block: tl.constexpr):
    row = tl.program_id(0)
    dim = tl.program_id(1) * block + tl.arange(0, block)
    physical = tl.load(logical_rows + tl.load(token_ids + row))
    other = tl.load(logical_rows + tl.load(token_ids + 1 - row))
    active = dim < width
    is_low = physical >= exact
    use_both = is_low & (other >= exact)
    stored = tl.load(exact_weight + physical * width + dim, mask=active & ~is_low, other=0)
    joint = tl.load(both + row * width + dim, mask=active & use_both, other=0)
    single = tl.load(mixed + dim, mask=active & is_low & ~use_both, other=0)
    tl.store(out + row * width + dim, tl.where(is_low, tl.where(use_both, joint, single), stored), mask=active)


class FusedBatchTwoParentInput(nn.Module):
    """Preserve native compact GEMM arithmetic for both the mixed and all-low-rank cases."""

    def __init__(self, original):
        super().__init__()
        self.original = original
        self.width = original.weight.size(1)
        self.rank = original.basis.size(0)
        self.exact = original.weight.size(0)
        if (original.weight.dtype != torch.bfloat16 or original.basis.dtype != torch.bfloat16
                or original.coefficients.dtype != torch.bfloat16 or original.logical_rows.dtype != torch.long
                or not all(x.is_contiguous() for x in (original.logical_rows, original.weight, original.coefficients))):
            raise ValueError("Expected the unchanged tied BF16 vocabulary and original logical rows")

    @property
    def weight(self):
        return self.original.weight

    def forward(self, input_ids):
        source = self.original
        if input_ids.shape != (2, 1) or not input_ids.is_cuda or self.training:
            return source(input_ids)
        tokens = input_ids.contiguous()
        both = source.coefficients.new_empty((2, self.rank))
        mixed = source.coefficients.new_empty((1, self.rank))
        _read_batch_two_factors[(1,)](tokens, source.logical_rows, source.coefficients, both, mixed,
                                     self.exact, self.rank, triton.next_power_of_2(self.rank), num_warps=1)
        # A mixed batch uses one GEMM row even though its full requested batch size is two.
        reconstructed_both = linear(both, source.basis.T)
        reconstructed_mixed = linear(mixed, source.basis.T)
        out = source.weight.new_empty((2, 1, self.width))
        block = 256
        _write_batch_two_input[(2, triton.cdiv(self.width, block))](tokens, source.logical_rows, source.weight,
                                                                  reconstructed_both, reconstructed_mixed, out,
                                                                  self.exact, self.width, block, num_warps=4)
        return out
