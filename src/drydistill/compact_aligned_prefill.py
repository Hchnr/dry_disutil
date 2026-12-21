"""Use padded backing storage for compact Q/K prefill GEMMs at inference time."""

from contextlib import contextmanager

import torch
import torch.nn.functional as F
import triton
from torch import nn

from .compact_pair_prefill import CompactPairPrefill
from .compact_projection_prefill import CompactPrefillRows, _restore_rows


class AlignedQKWeights:
    """Keep the loaded logical parameter slices as disjoint views of padded storage."""

    @torch.inference_mode()
    def __init__(self, model, alignment=128):
        if model.training or model.device.type != "cuda" or alignment <= 0:
            raise ValueError("Aligned prefill is an inference-only CUDA path")
        self.buffers = {}
        self.padding_bytes = 0
        for layer in model.model.layers:
            for module in (layer.self_attn.q_proj, layer.self_attn.k_proj):
                weight = module.weight
                if weight.dtype != torch.bfloat16 or not weight.is_contiguous():
                    raise ValueError("The original compact Q/K weight must be contiguous BF16")
                rows = weight.shape[0]
                linear = rows - int(module.diagonal)
                padded = triton.cdiv(linear, alignment) * alignment
                backing = weight.new_zeros((max(rows, padded), weight.shape[1]))
                backing[:rows].copy_(weight)
                module.weight = nn.Parameter(backing[:rows], requires_grad=False)
                if not module.weight.equal(weight):
                    raise ValueError("Preparing alignment changed an original BF16 weight")
                self.buffers[module] = (backing[:padded], linear)
                self.padding_bytes += (backing.numel() - weight.numel()) * weight.element_size()


class _AlignedRows:
    def __init__(self, reference, weights):
        self.module = reference.module
        self.eager = reference.eager
        self.supports = reference.supports
        self.inverse = reference.inverse
        self.diagonal = reference.diagonal
        self.active = reference.active
        self.weight, self.linear = weights.buffers[self.module]

    def forward(self, hidden, square=None):
        module = self.module
        thin = F.linear(hidden, self.weight)
        if module.rank:
            energy = thin[..., self.active:self.linear].float().square().sum(dim=-1)
            if self.diagonal is not None:
                energy = energy + (square if square is not None else hidden.float().square()) @ self.diagonal
            energy = energy.sqrt().to(thin.dtype)
        else:
            energy = thin
        output = thin.new_empty((*hidden.shape[:-1], module.out_features))
        rows = hidden.shape[0] * hidden.shape[1]
        block = 512
        _restore_rows[(triton.cdiv(rows * module.out_features, block),)](
            thin, self.inverse, energy, output, rows, thin.shape[-1], module.energy_slot,
            module.out_features, bool(module.rank), block,
        )
        return output


class AlignedCompactPairPrefill:
    """Switch only student prefill GEMMs while sharing one native decode runtime."""

    def __init__(self, model, batch, weights):
        self.runtime = CompactPairPrefill(model, batch)
        with self.runtime.decode.active():
            self.aligned = CompactPrefillRows(model)
        for pair in self.aligned.pairs:
            pair.query = _AlignedRows(pair.query, weights)
            pair.key = _AlignedRows(pair.key, weights)

    @contextmanager
    def active(self, *, aligned=False):
        prefill = self.aligned if aligned else self.runtime.rows
        with self.runtime.decode.active(), prefill.active():
            yield
