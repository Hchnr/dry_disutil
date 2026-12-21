"""Restore paired zero-carrier OLMo Q/K rows without separate clear and scatter launches."""

from contextlib import ExitStack, contextmanager
from unittest.mock import patch

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from .query_compact import CompactProjection


@triton.jit
def _restore_pair(query, key, inverse, out_q, out_k,
                  THIN: tl.constexpr, WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    row, tile = tl.program_id(0), tl.program_id(1)
    cols = tile * BLOCK + tl.arange(0, BLOCK)
    source = tl.load(inverse + cols)
    q = tl.load(query + row * THIN + source, source >= 0, 0)
    k = tl.load(key + row * THIN + source, source >= 0, 0)
    tl.store(out_q + row * WIDTH + cols, q)
    tl.store(out_k + row * WIDTH + cols, k)


class _ZeroPair:
    def __init__(self, q, k):
        if (any(not isinstance(p, CompactProjection) or p.rank or p.diagonal for p in (q, k))
                or q.weight.device.type != "cuda" or q.weight.dtype != torch.bfloat16
                or q.weight.shape != k.weight.shape or q.weight.device != k.weight.device
                or q.weight.dtype != k.weight.dtype or q.out_features != k.out_features
                or q.out_features % 256 or not q.keep.equal(k.keep)):
            raise ValueError("Expected two native BF16 projections with the same zero-carrier coordinates")
        self.query, self.key = q, k
        self.width = q.out_features
        self.inverse = torch.full((self.width,), -1, device=q.weight.device, dtype=torch.int32)
        self.inverse[q.keep] = torch.arange(q.keep.numel(), device=q.weight.device, dtype=torch.int32)
        self.pending = None
        self.calls = {}

    def q(self, hidden):
        if self.pending is not None:
            raise ValueError("The previous restored key did not reach its matching attention call")
        # Keep the native GEMM shapes, weights, output layout and accumulation policy.
        thin_q = F.linear(hidden, self.query.weight)
        thin_k = F.linear(hidden, self.key.weight)
        out_q, out_k = (tensor.new_empty((*hidden.shape[:-1], self.width)) for tensor in (thin_q, thin_k))
        block = 256
        _restore_pair[(hidden.numel() // hidden.shape[-1], self.width // block)](
            thin_q, thin_k, self.inverse, out_q, out_k, thin_q.shape[-1], self.width, block,
        )
        geometry = tuple(hidden.shape[:-1])
        self.calls[geometry] = self.calls.get(geometry, 0) + 1
        self.pending = hidden, out_k
        return out_q

    def k(self, hidden):
        result, self.pending = self.pending, None
        if result is None or result[0] is not hidden:
            raise ValueError("The key projection requires the same activation as its preceding query")
        return result[1]


class ZeroQueryKeyRestore:
    """Pair zero-row restoration while retaining the original full-width RMS and attention."""

    @torch.inference_mode()
    def __init__(self, model):
        self.pairs = {}
        for i, block in enumerate(model.model.layers):
            q, k = block.self_attn.q_proj, block.self_attn.k_proj
            if isinstance(q, CompactProjection) or isinstance(k, CompactProjection):
                self.pairs[i] = _ZeroPair(q, k)
        if not self.pairs:
            raise ValueError("There are no zero-carrier Q/K layers to restore")
        self.running = False

    @contextmanager
    def active(self):
        if self.running:
            raise ValueError("The paired restoration scope is serialized on one request stream")
        self.running = True
        try:
            with ExitStack() as scope:
                for pair in self.pairs.values():
                    scope.enter_context(patch.object(pair.query, "forward", pair.q))
                    scope.enter_context(patch.object(pair.key, "forward", pair.k))
                yield
                if any(pair.pending is not None for pair in self.pairs.values()):
                    raise ValueError("A captured query did not publish its matching key")
        finally:
            for pair in self.pairs.values():
                pair.pending = None
            self.running = False
