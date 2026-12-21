"""Single-transfer prefill for the original Qwen input-complement rows."""

import torch
import triton
from torch.nn.functional import embedding, linear

from .qwen_parent_prefill_input import _prefill_lookup


class SingleTransferPrefill:
    """Use the known request tokens to build and correct low rows in one pass."""

    def __init__(self, vocabulary):
        self.vocabulary = vocabulary

    def prefill(self, ids, host_rows, logical_cpu):
        """Host rows must come from the exact tokenization used to create ids."""
        if (ids.ndim != 2 or not ids.is_cuda or not ids.is_contiguous()
                or len(host_rows) != ids.size(0) or any(len(row) != ids.size(1) for row in host_rows)):
            raise ValueError("Expected matching contiguous CUDA and host token rows")
        vocab = self.vocabulary
        exact, width = vocab.weight.shape
        flat = (token for row in host_rows for token in row)
        near = [(i, logical_cpu[token] - exact) for i, token in enumerate(flat) if logical_cpu[token] >= exact]
        count = ids.numel()
        hidden = vocab.weight.new_empty((count, width))
        block = 512
        _prefill_lookup[(triton.cdiv(count * width, block),)](
            ids, vocab.logical_rows, vocab.weight, hidden, count, width, exact, block)
        if near:
            host = torch.empty((len(near), 2), dtype=torch.long, pin_memory=True)
            host.copy_(torch.tensor(near, dtype=torch.long))
            slots = host.to(ids.device, non_blocking=True)
            positions, rows = slots[:, 0].contiguous(), slots[:, 1].contiguous()
            base = linear(embedding(rows, vocab.coefficients), vocab.basis.T)
            hidden.index_copy_(0, positions, vocab.supplement(base, rows))
        return hidden.view(*ids.shape, width)
