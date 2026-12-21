"""Exact paired inference for the BF16 shared residual Q/K checkpoint."""

from contextlib import contextmanager

import torch
import triton
import triton.language as tl
from torch.nn import functional as F

from .olmo_shared_qk_residual import ResidualProjection, ResidualRMSNorm


@triton.jit
def _scatter_one(thin, index, energy, raw, row, slot, valid, stride: tl.constexpr, width: tl.constexpr,
                 energy_slot: tl.constexpr):
    source = tl.load(index + slot, valid, other=-1)
    value = tl.load(thin + row * stride + source, valid & (source >= 0), other=0)
    repaired = tl.where(slot == energy_slot, tl.load(energy + row), value)
    tl.store(raw + row * width + slot, repaired, valid)


@triton.jit
def _scatter_pair(q, k, qmap, kmap, qe, ke, raw, rows: tl.constexpr, width: tl.constexpr,
                  qstride: tl.constexpr, kstride: tl.constexpr, qs: tl.constexpr, ks: tl.constexpr,
                  block: tl.constexpr):
    row = tl.program_id(1)
    slot = tl.program_id(2) * block + tl.arange(0, block)
    valid = slot < width
    if tl.program_id(0) == 0:
        _scatter_one(q, qmap, qe, raw, row, slot, valid, qstride, width, qs)
    else:
        _scatter_one(k, kmap, ke, raw + rows * width, row, slot, valid, kstride, width, ks)


@triton.jit
def _calibrate_one(raw, extra, dstmap, inv, base_gain, extra_gain, row, slot, valid,
                   width: tl.constexpr, stride: tl.constexpr):
    dst = tl.load(dstmap + slot, valid, other=-1)
    use_extra = dst >= 0
    ordinary = tl.load(raw + row * width + slot, valid, other=0).to(tl.float32)
    overlay = tl.load(extra + row * stride + dst, valid & use_extra, other=0).to(tl.float32)
    ordinary_gain = tl.load(base_gain + slot, valid, other=0).to(tl.float32)
    overlay_gain = tl.load(extra_gain + dst, valid & use_extra, other=0).to(tl.float32)
    value = tl.where(use_extra, overlay, ordinary)
    gain = tl.where(use_extra, overlay_gain, ordinary_gain)
    normalized = (value * tl.load(inv + row)) * gain
    tl.store(raw + row * width + slot, normalized, valid)


@triton.jit
def _finish_pair(raw, qe, ke, qm, km, qi, ki, qg, kg, qeg, keg, rows: tl.constexpr, width: tl.constexpr,
                 qstride: tl.constexpr, kstride: tl.constexpr, block: tl.constexpr):
    row = tl.program_id(1)
    slot = tl.program_id(2) * block + tl.arange(0, block)
    valid = slot < width
    if tl.program_id(0) == 0:
        _calibrate_one(raw, qe, qm, qi, qg, qeg, row, slot, valid, width, qstride)
    else:
        _calibrate_one(raw + rows * width, ke, km, ki, kg, keg, row, slot, valid, width, kstride)


def _slot_map(width, source, device):
    index = torch.full((width,), -1, dtype=torch.int32, device=device)
    index[source] = torch.arange(len(source), dtype=torch.int32, device=device)
    return index


class SharedResidualPair:
    """Compute each factor projection once and keep the original FP32 RMS reduction order."""

    def __init__(self, attention):
        self.proj = (attention.q_proj, attention.k_proj)
        self.norm = (attention.q_norm, attention.k_norm)
        if not all(isinstance(p, ResidualProjection) for p in self.proj) or not all(
            isinstance(n, ResidualRMSNorm) for n in self.norm
        ):
            raise ValueError("Expected the self-contained shared Q/K residual checkpoint")
        self.basis = self.proj[0].basis_ref()
        if self.basis is None or self.basis is not self.proj[1].basis_ref():
            raise ValueError("Q/K input factor storage is not shared")
        self.core = tuple(p.base for p in self.proj)
        q, k = self.core
        self.device, self.dtype = q.weight.device, q.weight.dtype
        self.in_features, self.out_features = q.weight.shape[1], q.out_features
        if (self.device.type != "cuda" or self.dtype != torch.bfloat16
                or (k.weight.device, k.weight.dtype, k.weight.shape[1], k.out_features)
                != (self.device, self.dtype, self.in_features, self.out_features)
                or not all(p.diagonal and p.rank >= 1 for p in self.core)):
            raise ValueError("Expected matching BF16 CUDA Q/K projections with diagonal RMS repair")
        self.live = tuple(len(m.keep) for m in self.core)
        self.slots = tuple(m.energy_slot for m in self.core)
        self.diagonal = tuple(m.weight[-1].float().square() for m in self.core)
        self.weights = tuple(m.weight[:-1] for m in self.core)
        self.inverse = tuple(_slot_map(self.out_features, m.keep, self.device) for m in self.core)
        self.extra = tuple(_slot_map(self.out_features, n.rows, self.device) for n in self.norm)
        self.original = tuple(m.forward for m in (*self.proj, *self.norm))
        self.epsilon = tuple(n.base.variance_epsilon for n in self.norm)
        self.gain = tuple(n.base.weight for n in self.norm)
        self.recovered_gain = tuple(n.gains for n in self.norm)
        self.pending = None

    @property
    def extra_bytes(self):
        return sum(t.numel() * t.element_size() for t in (*self.diagonal, *self.inverse, *self.extra))

    def supported(self, hidden):
        return (
            not torch.is_grad_enabled() and hidden.shape[-1] == self.in_features and hidden.ndim == 3
            and hidden.is_contiguous() and hidden.device == self.device and hidden.dtype == self.dtype
            and hidden.numel() > 0
        )

    def calculate(self, hidden):
        batch_shape = hidden.shape[:-1]
        rows = hidden.numel() // self.in_features
        thin = tuple(F.linear(hidden, w) for w in self.weights)
        square = hidden.float().square()
        energies = tuple(
            (x[..., n:].float().square().sum(-1) + square @ d).sqrt().to(hidden.dtype)
            for x, n, d in zip(thin, self.live, self.diagonal, strict=True)
        )
        latent = self.basis(hidden)
        extra = tuple(F.linear(latent, m.coefficients) for m in self.proj)
        raw = hidden.new_empty((2, *batch_shape, self.out_features))
        block = 512
        grid = (2, rows, triton.cdiv(self.out_features, block))
        _scatter_pair[grid](
            *thin, *self.inverse, *energies, raw, rows, self.out_features, *(v.shape[-1] for v in thin),
            *self.slots, block,
        )
        inv = tuple((r.float().square().mean(-1, keepdim=True) + eps).rsqrt()
                    for r, eps in zip(raw.unbind(0), self.epsilon, strict=True))
        _finish_pair[grid](
            raw, *extra, *self.extra, *inv, *self.gain, *self.recovered_gain, rows, self.out_features,
            *(v.shape[-1] for v in extra), block, enable_fp_fusion=False,
        )
        return raw.unbind(0)

    def q(self, hidden):
        self.pending = None
        if not self.supported(hidden):
            return self.original[0](hidden)
        q, k = self.calculate(hidden)
        self.pending = hidden, k
        return q

    def k(self, hidden):
        work, self.pending = self.pending, None
        if work is not None and work[0] is hidden:
            return work[1]
        return self.original[1](hidden)

    def norm_q(self, packed):
        return packed if packed.shape[-1] == self.out_features else self.original[2](packed)

    def norm_k(self, packed):
        return packed if packed.shape[-1] == self.out_features else self.original[3](packed)


class SharedResidualInference:
    """Opt in locally on one CUDA stream, without modifying or copying model parameters."""

    @torch.inference_mode()
    def __init__(self, model):
        if model.training or model.device.type != "cuda":
            raise ValueError("Expected CUDA inference on an evaluation model")
        self.pairs = tuple(SharedResidualPair(layer.self_attn) for layer in model.model.layers)
        self.stream = torch.cuda.current_stream(model.device)
        self.active_now = False

    @property
    def resident_extra_bytes(self):
        return sum(pair.extra_bytes for pair in self.pairs)

    @contextmanager
    def active(self):
        if self.active_now or torch.cuda.current_stream(self.stream.device) != self.stream:
            raise ValueError("Pairing must be serialized on its construction stream")
        for pair in self.pairs:
            if any(m.forward != f for m, f in zip((*pair.proj, *pair.norm), pair.original, strict=True)):
                raise ValueError("A different Q/K runtime is already active")
        self.active_now = True
        try:
            for p in self.pairs:
                p.proj[0].forward, p.proj[1].forward = p.q, p.k
                p.norm[0].forward, p.norm[1].forward = p.norm_q, p.norm_k
            yield
        finally:
            for p in self.pairs:
                for m, f in zip((*p.proj, *p.norm), p.original, strict=True):
                    m.forward = f
                p.pending = None
            self.active_now = False
