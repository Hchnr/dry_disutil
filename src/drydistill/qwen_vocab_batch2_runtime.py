"""Opt-in exact Qwen vocabulary path for two single-token requests."""

import torch
import triton
import triton.language as tl
from torch import nn
from torch.nn.functional import embedding, linear


@triton.jit
def _merge_batch_two_vocabulary(dense, reduced, rows, output,
                                DENSE: tl.constexpr, REDUCED: tl.constexpr,
                                LOGICAL: tl.constexpr, BLOCK: tl.constexpr):
    batch = tl.program_id(0)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    physical = tl.load(rows + col, mask=col < LOGICAL, other=0)
    kept = physical < DENSE
    exact = tl.load(dense + batch * DENSE + physical, mask=(col < LOGICAL) & kept, other=0)
    approx = tl.load(reduced + batch * REDUCED + physical - DENSE, mask=(col < LOGICAL) & ~kept, other=0)
    tl.store(output + batch * LOGICAL + col, tl.where(kept, exact, approx), mask=col < LOGICAL)


class BatchTwoSubspaceInput(nn.Module):
    """Keep the original one-row or two-row BF16 input reconstruction."""

    def __init__(self, original):
        super().__init__()
        self.original = original
        self.weight = original.weight

    def forward(self, input_ids):
        if input_ids.shape != (2, 1):
            return self.original(input_ids)
        vocab = self.original
        rows = vocab.logical_rows.index_select(0, input_ids.reshape(2))
        boundary = vocab.weight.size(0)
        low = rows >= boundary
        dense = embedding(rows.clamp_max(boundary - 1), vocab.weight)
        coefficient = embedding((rows - boundary).clamp_min(0), vocab.coefficients)
        both = linear(coefficient, vocab.basis.T)
        one = linear(torch.where(low[0], coefficient[:1], coefficient[1:]), vocab.basis.T)
        reconstruction = torch.where(low.all(), both, one)
        return torch.where(low[:, None], reconstruction, dense).unsqueeze(1)


class BatchTwoSubspaceOutput(nn.Module):
    """Preserve both native BF16 GEMMs and merge each batch row separately."""

    def __init__(self, original):
        super().__init__()
        self.original = original
        self.weight = original.weight

    def forward(self, hidden):
        if hidden.shape != (2, 1, self.weight.size(1)):
            return self.original(hidden)
        vocab = self.original
        dense = linear(hidden, vocab.weight)
        approx = linear(linear(hidden, vocab.basis), vocab.coefficients)
        count = vocab.logical_rows.numel()
        output = dense.new_empty((2, 1, count))
        block = 1024
        _merge_batch_two_vocabulary[(2, triton.cdiv(count, block))](
            dense, approx, vocab.logical_rows, output, dense.size(-1), approx.size(-1), count, block,
        )
        return output
