"""Preserve compact Q/K math while restoring rows with one Triton copy."""

from contextlib import contextmanager

import torch
import triton
import triton.language as tl
from torch.nn import functional as F

from .query_compact import CompactProjection


@triton.jit(do_not_specialize=["rows", "stride", "energy_slot"])
def _restore_rows(thin, inverse, energy, output, rows, stride, energy_slot,
                  OUT: tl.constexpr, RANKED: tl.constexpr, BLOCK: tl.constexpr):
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    row = index // OUT
    column = index % OUT
    source = tl.load(inverse + column)
    value = tl.load(thin + row * stride + source, (row < rows) & (source >= 0), other=0)
    if RANKED:
        extra = tl.load(energy + row, (row < rows) & (column == energy_slot), other=0)
        value = tl.where(column == energy_slot, extra, value)
    tl.store(output + index, value, row < rows)


class _RestoreProjection:
    def __init__(self, module):
        self.module = module
        self.eager = module.forward
        self.active = module.keep.numel()
        self.inverse = torch.full((module.out_features,), -1, device=module.weight.device, dtype=torch.int32)
        self.inverse[module.keep] = torch.arange(self.active, device=self.inverse.device, dtype=self.inverse.dtype)
        self.diagonal = module.weight[-1].float().square() if module.diagonal else None

    def supports(self, hidden):
        return (hidden.ndim == 3 and hidden.shape[1] > 1 and hidden.dtype == self.module.weight.dtype
                and hidden.device == self.module.weight.device and hidden.is_contiguous())

    def forward(self, hidden, square=None):
        module = self.module
        thin = F.linear(hidden, module.weight[:-1] if module.diagonal else module.weight)
        if module.rank:
            energy = thin[..., self.active:].float().square().sum(-1)
            if self.diagonal is not None:
                energy = energy + (square if square is not None else hidden.float().square()) @ self.diagonal
            energy = energy.sqrt().to(thin.dtype)
        else:
            energy = thin
        output = thin.new_empty((*thin.shape[:-1], module.out_features))
        rows = hidden.shape[0] * hidden.shape[1]
        block = 512
        with torch.cuda.device(hidden.device):
            _restore_rows[(triton.cdiv(rows * module.out_features, block),)](
                thin, self.inverse, energy, output, rows, thin.shape[-1], module.energy_slot,
                module.out_features, bool(module.rank), block,
            )
        return output


class _PrefillPair:
    def __init__(self, query, key):
        self.query = _RestoreProjection(query)
        self.key = _RestoreProjection(key)
        self.pending = None

    def project_q(self, hidden):
        self.pending = None
        if not self.query.supports(hidden):
            return self.query.eager(hidden)
        square = hidden.float().square() if self.query.diagonal is not None and self.key.diagonal is not None else None
        if square is not None:
            self.pending = hidden, square
        return self.query.forward(hidden, square)

    def project_k(self, hidden):
        pending, self.pending = self.pending, None
        if not self.key.supports(hidden):
            return self.key.eager(hidden)
        square = pending[1] if pending is not None and pending[0] is hidden else None
        return self.key.forward(hidden, square)


class CompactPrefillRows:
    """Opt in for serialized multi-token CUDA inference on the current stream."""

    @torch.inference_mode()
    def __init__(self, model):
        if model.training or model.device.type != "cuda":
            raise ValueError("Row restoration requires an evaluation CUDA model")
        self.pairs = [
            _PrefillPair(q, k)
            for layer in model.model.layers
            for q, k in ((layer.self_attn.q_proj, layer.self_attn.k_proj),)
            if isinstance(q, CompactProjection) and isinstance(k, CompactProjection)
        ]
        if not self.pairs:
            raise ValueError("No compact query/key pair was found")
        devices = dict.fromkeys(proj.module.weight.device for pair in self.pairs for proj in (pair.query, pair.key))
        self.streams = {device: torch.cuda.current_stream(device) for device in devices}
        self.running = False

    @contextmanager
    def active(self):
        if self.running or any(torch.cuda.current_stream(device) != stream for device, stream in self.streams.items()):
            raise ValueError("Prefill must use the original CUDA stream on each device and cannot be nested")
        self.running = True
        try:
            for pair in self.pairs:
                pair.query.module.forward = pair.project_q
                pair.key.module.forward = pair.project_k
            yield
        finally:
            for pair in self.pairs:
                pair.query.module.forward = pair.query.eager
                pair.key.module.forward = pair.key.eager
                pair.pending = None
            self.running = False
