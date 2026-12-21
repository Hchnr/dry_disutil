"""Optional Qwen prefilling with trusted CPU token IDs and no dynamic CUDA row count."""

import torch
import triton
import triton.language as tl
from torch.nn.functional import embedding, linear


@triton.jit
def _prefill_lookup(tokens, logical_rows, weight, out, count: tl.constexpr,
                    width: tl.constexpr, exact: tl.constexpr, block: tl.constexpr):
    index = tl.program_id(0) * block + tl.arange(0, block)
    active = index < count * width
    token = tl.load(tokens + index // width, mask=active, other=0)
    physical = tl.load(logical_rows + token, mask=active, other=0)
    # Near rows will be replaced by the same compact BF16 product as the native input.
    physical = tl.minimum(physical, exact - 1)
    value = tl.load(weight + physical * width + index % width, mask=active, other=0)
    tl.store(out + index, value, mask=active)


def parent_prefill_embeddings(vocab, device_ids, host_token_rows, logical_cpu):
    """Apply the original tied vocabulary to a request whose CPU and CUDA IDs share one source.

    `host_token_rows` comes from the same tokenization used to construct `device_ids`.
    `logical_cpu` is the original checkpoint token-to-row mapping, before any model work.
    """
    if not device_ids.is_cuda or device_ids.ndim != 2 or not device_ids.is_contiguous():
        raise ValueError("The optional prefiller expects a contiguous CUDA token matrix")
    if len(host_token_rows) != device_ids.size(0) or any(len(x) != device_ids.size(1) for x in host_token_rows):
        raise ValueError("CPU token rows must be the same request and shape")
    count, (exact, width) = device_ids.numel(), vocab.weight.shape
    flat = (token for row in host_token_rows for token in row)
    near = [(i, logical_cpu[token] - exact) for i, token in enumerate(flat) if logical_cpu[token] >= exact]
    hidden = vocab.weight.new_empty((count, width))
    block = 512
    _prefill_lookup[(triton.cdiv(count * width, block),)](device_ids, vocab.logical_rows, vocab.weight, hidden,
                                                        count, width, exact, block)
    if near:
        # This second transfer is part of request timing. Allocation and copy use the caller's stream.
        host_near = torch.empty((len(near), 2), dtype=torch.long, pin_memory=True)
        host_near.copy_(torch.tensor(near, dtype=torch.long))
        indices = host_near.to(device_ids.device, non_blocking=True)
        positions, nearby = indices[:, 0].contiguous(), indices[:, 1].contiguous()
        factors = embedding(nearby, vocab.coefficients)
        hidden.index_copy_(0, positions, linear(factors, vocab.basis.T))
    return hidden.view(*device_ids.shape, width)
