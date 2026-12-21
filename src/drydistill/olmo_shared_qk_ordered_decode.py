"""Fuse the registered one-row CUDA RMS reduction into shared Q/K restoration."""

import torch
import triton
import triton.language as tl
from torch.nn import functional as F

from .olmo_shared_qk_inference import SharedResidualInference, SharedResidualPair

QUALIFIED_TORCH = "2.12.0a0+0291f960b6.nv26.04.48445190"


@triton.jit
def _inverse_rms_row(value, eps: tl.constexpr):
    # PyTorch's FP32 contiguous one-row mean on this configuration uses
    # 512 lanes and four independent vector lanes, each fed twice.
    lo, hi = tl.split(tl.trans(tl.reshape(value, (2, 512, 4)), (1, 2, 0)))
    summed = lo * lo + hi * hi
    even, odd = tl.split(tl.reshape(summed, (512, 2, 2)))
    x0, x2 = tl.split(even)
    x1, x3 = tl.split(odd)
    value_sum = ((x0 + x1) + x2) + x3
    for shift in tl.static_range(8, -1, -1):
        a, b = tl.split(tl.trans(tl.reshape(value_sum, (2, 1 << shift)), (1, 0)))
        value_sum = a + b
    return tl.rsqrt(tl.sum(value_sum, axis=0) * (1.0 / 4096) + eps)


@triton.jit
def _ordered_side(thin, source_map, energy, residual, output_map, gain, gain_extra, output, slot,
                  energy_slot: tl.constexpr, epsilon: tl.constexpr):
    source = tl.load(source_map + slot)
    value = tl.load(thin + source, source >= 0, other=0).to(tl.float32)
    value = tl.where(slot == energy_slot, tl.load(energy).to(tl.float32), value)
    inv = _inverse_rms_row(value, epsilon)
    dst = tl.load(output_map + slot)
    use_extra = dst >= 0
    extra = tl.load(residual + dst, use_extra, other=0).to(tl.float32)
    raw_gain = tl.load(gain + slot).to(tl.float32)
    extra_gain = tl.load(gain_extra + dst, use_extra, other=0).to(tl.float32)
    result = (tl.where(use_extra, extra, value) * inv) * tl.where(use_extra, extra_gain, raw_gain)
    tl.store(output + slot, result)


@triton.jit
def _ordered_pair(q, k, qmap, kmap, qenergy, kenergy, qr, kr, qextra, kextra, qg, kg, qeg, keg, out,
                  qs: tl.constexpr, ks: tl.constexpr, qe: tl.constexpr, ke: tl.constexpr):
    index = tl.arange(0, 4096)
    if tl.program_id(0) == 0:
        _ordered_side(q, qmap, qenergy, qr, qextra, qg, qeg, out, index, qs, qe)
    else:
        _ordered_side(k, kmap, kenergy, kr, kextra, kg, keg, out + 4096, index, ks, ke)


@triton.jit
def _inspect_means(raw, output, eps: tl.constexpr):
    row = tl.program_id(0)
    v = tl.load(raw + row * 4096 + tl.arange(0, 4096)).to(tl.float32)
    tl.store(output + row, _inverse_rms_row(v, eps))


class OrderedDecodePair(SharedResidualPair):
    def __init__(self, attention):
        super().__init__(attention)
        self.ordered_b1 = (
            self.out_features == 4096
            and torch.cuda.get_device_capability(self.device) == (9, 0)
            and torch.__version__ == QUALIFIED_TORCH
        )

    def calculate(self, hidden):
        if not self.ordered_b1 or hidden.shape != (1, 1, self.in_features):
            return super().calculate(hidden)
        thin = tuple(F.linear(hidden, w) for w in self.weights)
        square = hidden.float().square()
        energy = tuple(
            (x[..., n:].float().square().sum(-1) + square @ d).sqrt().to(hidden.dtype)
            for x, n, d in zip(thin, self.live, self.diagonal, strict=True)
        )
        latent = self.basis(hidden)
        extra = tuple(F.linear(latent, m.coefficients) for m in self.proj)
        out = hidden.new_empty((2, 1, 1, self.out_features))
        _ordered_pair[(2,)](
            *thin, *self.inverse, *energy, *extra, *self.extra, *self.gain, *self.recovered_gain,
            out, *self.slots, *self.epsilon, num_warps=16, enable_fp_fusion=False,
        )
        return out.unbind(0)


class OrderedSharedResidualInference(SharedResidualInference):
    """Keep the qualified paired prefill and use the fused ordered kernel for B1 decode."""

    @torch.inference_mode()
    def __init__(self, model):
        if model.training or model.device.type != "cuda":
            raise ValueError("Expected CUDA inference on an evaluation model")
        self.pairs = tuple(OrderedDecodePair(layer.self_attn) for layer in model.model.layers)
        self.stream = torch.cuda.current_stream(model.device)
        self.active_now = False
