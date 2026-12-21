"""Apply the packed Q/K gains without materializing dense runtime weights."""

import numpy as np
import torch
import triton
import triton.language as tl
from torch import nn
from triton.language.extra.cuda import libdevice

from olmo32b_exact_packed_qk_gain import PackedGainRMSNorm, SIDES, attrs, load_packed


@triton.jit
def affine_gain(x, active, words, out, size, width: tl.constexpr, block: tl.constexpr):
    starts = tl.program_id(0) * block + tl.arange(0, block)
    column = starts % width
    valid = starts < size
    word = tl.load(words + column // 32, mask=valid, other=0).to(tl.uint64)
    mask = word.to(tl.uint32)
    lower = tl.full((block,), 1, tl.uint32) << (column % 32)
    preceding = (mask & (lower - 1)).to(tl.int32, bitcast=True)
    position = (word >> 32).to(tl.int32) + libdevice.popc(preceding)
    gain = tl.load(active + position, mask=valid & ((mask & lower) != 0), other=0.0).to(tl.float32)
    scaled = tl.load(x + starts, mask=valid, other=0.0).to(tl.float32)
    # Multiplication by +0 preserves the sign of negative zero in native K/V.
    tl.store(out + starts, scaled * gain, mask=valid)


def packed_index(keep, width):
    kept = keep.detach().to(device="cpu", dtype=torch.int64).numpy()
    if len(kept) and (kept[0] < 0 or kept[-1] >= width or np.any(kept[1:] <= kept[:-1])):
        raise ValueError("Expect strictly increasing valid projection coordinates")
    bits = np.zeros((width + 31) // 32, dtype=np.uint32)
    indices = np.left_shift(np.uint32(1), (kept % 32).astype(np.uint32))
    np.bitwise_or.at(bits, kept // 32, indices)
    counts = np.fromiter((int(word).bit_count() for word in bits), dtype=np.int64, count=len(bits))
    prefix = counts.cumsum() - counts
    if int(counts.sum()) != len(kept):
        raise ValueError("Packed gain mask changed cardinality")
    return torch.from_numpy((prefix << 32) | bits.astype(np.int64))


class BitmaskGainRMSNorm(PackedGainRMSNorm):
    """Keep stock FP32 RMS operations; fuse indexed affine gain and conversion."""

    def __init__(self, projection, epsilon, weight):
        super().__init__(projection, epsilon)
        self.weight = nn.Parameter(weight, requires_grad=False)
        self.register_buffer("words", packed_index(projection.keep, projection.out_features).to(weight.device),
                             persistent=False)

    def forward(self, hidden_states):
        if not hidden_states.is_cuda or self.training or torch.is_grad_enabled():
            return super().forward(hidden_states)
        input_dtype = hidden_states.dtype
        x = hidden_states.to(torch.float32)
        variance = x.pow(2).mean(-1, keepdim=True)
        normalized = (x * torch.rsqrt(variance + self.variance_epsilon)).contiguous()
        out = torch.empty_like(normalized, dtype=input_dtype)
        if out.numel():
            affine_gain[(triton.cdiv(out.numel(), 128),)](
                normalized, self.weight, self.words, out, out.numel(), self.out_features, 128,
                enable_fp_fusion=False)
        return out


@torch.inference_mode()
def use_bitmask(model):
    norms = [(layer, side, *attrs(layer, side)) for layer in model.model.layers for side in SIDES]
    if model.training or any(not isinstance(norm, PackedGainRMSNorm) for _, _, _, norm in norms):
        raise ValueError("The bitmask gain path requires an evaluated packed checkpoint")
    for layer, side, proj, norm in norms:
        new = BitmaskGainRMSNorm(proj, norm.variance_epsilon, norm.weight.detach()).eval()
        setattr(layer.self_attn, f"{side}_norm", new)
    return model


@torch.inference_mode()
def load_bitmask(folder, devices):
    return use_bitmask(load_packed(folder, devices))
