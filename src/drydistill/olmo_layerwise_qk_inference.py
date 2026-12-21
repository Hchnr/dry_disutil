"""Use exact paired restoration with either shared or independent layerwise Q/K factors."""

import torch
import triton
from torch.nn import functional as F

from . import olmo_shared_qk_inference as shared
from .olmo_shared_qk_inference import (
    SharedResidualInference,
    SharedResidualPair,
    _scatter_pair,
    _slot_map,
)
from .olmo_shared_qk_residual import ResidualProjection, ResidualRMSNorm


class LayerwiseResidualPair(SharedResidualPair):
    """Keep separate factor GEMMs when the stored input bases are distinct."""

    def __init__(self, attention):
        self.proj = attention.q_proj, attention.k_proj
        self.norm = attention.q_norm, attention.k_norm
        if not all(isinstance(p, ResidualProjection) for p in self.proj) or not all(
            isinstance(n, ResidualRMSNorm) for n in self.norm
        ):
            raise ValueError("Expected the BF16 residual factor checkpoint")
        self.bases = tuple(p.basis_ref() for p in self.proj)
        if any(b is None for b in self.bases):
            raise ValueError("Input factors have no registered parameter owner")
        self.shared = self.bases[0] is self.bases[1]
        if self.shared:
            super().__init__(attention)
            return
        self.core = tuple(p.base for p in self.proj)
        q, k = self.core
        self.device, self.dtype = q.weight.device, q.weight.dtype
        self.in_features, self.out_features = q.weight.shape[1], q.out_features
        if (
            self.device.type != "cuda" or self.dtype != torch.bfloat16
            or (k.weight.device, k.weight.dtype, k.weight.shape[1], k.out_features)
            != (self.device, self.dtype, self.in_features, self.out_features)
            or not all(p.diagonal and p.rank >= 1 for p in self.core)
        ):
            raise ValueError("Expected matching BF16 CUDA widths and original diagonal repairs")
        self.live = tuple(len(m.keep) for m in self.core)
        self.slots = tuple(m.energy_slot for m in self.core)
        self.diagonal = tuple(m.weight[-1].float().square() for m in self.core)
        self.weights = tuple(m.weight[:-1] for m in self.core)
        self.inverse = tuple(_slot_map(self.out_features, m.keep, self.device) for m in self.core)
        self.extra = tuple(_slot_map(self.out_features, m.rows, self.device) for m in self.norm)
        self.original = tuple(m.forward for m in (*self.proj, *self.norm))
        self.epsilon = tuple(m.base.variance_epsilon for m in self.norm)
        self.gain = tuple(m.base.weight for m in self.norm)
        self.recovered_gain = tuple(m.gains for m in self.norm)
        self.pending = None

    def calculate(self, hidden):
        if self.shared:
            return super().calculate(hidden)
        rows = hidden.numel() // self.in_features
        thin = tuple(F.linear(hidden, w) for w in self.weights)
        square = hidden.float().square()
        energy = tuple(
            (x[..., n:].float().square().sum(-1) + square @ d).sqrt().to(hidden.dtype)
            for x, n, d in zip(thin, self.live, self.diagonal, strict=True)
        )
        extra = tuple(F.linear(basis(hidden), m.coefficients)
                      for basis, m in zip(self.bases, self.proj, strict=True))
        raw = hidden.new_empty((2, *hidden.shape[:-1], self.out_features))
        block = 512
        grid = (2, rows, triton.cdiv(self.out_features, block))
        _scatter_pair[grid](
            *thin, *self.inverse, *energy, raw, rows, self.out_features, *(x.shape[-1] for x in thin),
            *self.slots, block,
        )
        inverse = tuple((r.float().square().mean(-1, keepdim=True) + eps).rsqrt()
                        for r, eps in zip(raw.unbind(0), self.epsilon, strict=True))
        shared._finish_pair[grid](
            raw, *extra, *self.extra, *inverse, *self.gain, *self.recovered_gain, rows, self.out_features,
            *(x.shape[-1] for x in extra), block, enable_fp_fusion=False,
        )
        return raw.unbind(0)


class LayerwiseResidualInference(SharedResidualInference):
    """Opt in on an inference stream without adding a duplicate weight tensor."""

    @torch.inference_mode()
    def __init__(self, model):
        if model.training or model.device.type != "cuda":
            raise ValueError("Expected CUDA inference on an evaluation model")
        self.pairs = tuple(LayerwiseResidualPair(layer.self_attn) for layer in model.model.layers)
        self.stream = torch.cuda.current_stream(model.device)
        self.active_now = False
