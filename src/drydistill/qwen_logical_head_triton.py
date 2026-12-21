"""Optional BF16 logical-logit expansion for the exact tied vocabulary checkpoint."""

import torch
import triton
import triton.language as tl
from torch import nn
from torch.nn.functional import linear


@triton.jit
def _logical_expand(values, row_map, output, physical: tl.constexpr, logical: tl.constexpr,
                    blocks_per_row: tl.constexpr, block: tl.constexpr):
    program = tl.program_id(axis=0)
    row = (program // blocks_per_row).to(tl.int64)
    columns = (program % blocks_per_row) * block + tl.arange(0, block)
    active = columns < logical
    physical_id = tl.load(row_map + columns, mask=active, other=0)
    logits = tl.load(values + row * physical + physical_id, mask=active, other=0)
    tl.store(output + row * logical + columns, logits, mask=active)


class TritonLogicalOutput(nn.Module):
    """Preserve every logical output value while using a 32-bit index gather."""

    def __init__(self, original):
        super().__init__()
        self.weight = original.weight
        self.register_buffer("logical_rows", original.logical_rows.to(torch.int32), persistent=False)

    def expand(self, values):
        physical, logical = values.size(-1), self.logical_rows.numel()
        if not values.is_cuda or values.dtype != torch.bfloat16 or not values.is_contiguous():
            return values.index_select(-1, self.logical_rows)
        result = values.new_empty((*values.shape[:-1], logical))
        rows = values.numel() // physical
        if rows:
            block = 1024
            blocks_per_row = triton.cdiv(logical, block)
            _logical_expand[(blocks_per_row * rows,)](values, self.logical_rows, result, physical, logical, blocks_per_row, block)
        return result

    def forward(self, hidden):
        return self.expand(linear(hidden, self.weight))
