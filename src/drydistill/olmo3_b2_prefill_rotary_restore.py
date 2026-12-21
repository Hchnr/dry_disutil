"""Fuse the last compact write with native BF16 OLMo 3 prefill RoPE."""

from contextlib import ExitStack, contextmanager
from unittest.mock import patch

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from transformers.models.olmo3 import modeling_olmo3
from triton.language.extra.cuda import libdevice

from .compact_decode_norm_batch import _restored_batch
from .olmo3_b2_prefill_short_terms import _square_prefill_inputs
from .olmo3_b2_rms_scalar_write import CompactOlmo3RMSScalarWritePairs, _energy_and_squares, _ScalarWritePair

PREFILL = (2, 1280, 4096)


@triton.jit
def _bf16(x):
    return tl.cast(x, tl.bfloat16, fp_downcast_rounding="rtne")


@triton.jit
def _rotary_side(thin, inverse, energy, mean, gain, out, cos, sin, stride, slot, row, low, high, pos,
                 COS_HALF: tl.constexpr, SIN_HALF: tl.constexpr, EPS: tl.constexpr):
    scale = libdevice.rsqrt(tl.load(mean + row) + EPS)
    early = _restored_batch(thin, inverse, energy, stride, slot, row, low).to(tl.float32)
    late = _restored_batch(thin, inverse, energy, stride, slot, row, high).to(tl.float32)
    # The original RMSNorm has one BF16 output. Each of the native RoPE
    # multiplications independently rounds to BF16 before their BF16 sum.
    a = _bf16(tl.load(gain + low) * (early * scale)).to(tl.float32)
    b = _bf16(tl.load(gain + high) * (late * scale)).to(tl.float32)
    cos_low = tl.load(cos + pos).to(tl.float32)
    sin_low = tl.load(sin + pos).to(tl.float32)
    cos_high = tl.load(cos + pos + COS_HALF).to(tl.float32)
    sin_high = tl.load(sin + pos + SIN_HALF).to(tl.float32)
    tl.store(out + row * 4096 + low,
             _bf16(a * cos_low).to(tl.float32) + _bf16(-b * sin_low).to(tl.float32))
    tl.store(out + row * 4096 + high,
             _bf16(b * cos_high).to(tl.float32) + _bf16(a * sin_high).to(tl.float32))


@triton.jit(do_not_specialize=["qstride", "kstride", "qslot", "kslot"])
def _rotary_restore(q, k, qm, km, qe, ke, qmean, kmean, qg, kg, qo, ko, cos, sin,
                    qstride, kstride, qslot, kslot, COS_B: tl.constexpr, SIN_B: tl.constexpr,
                    COS_T: tl.constexpr, SIN_T: tl.constexpr, BCAST: tl.constexpr,
                    Q_EPS: tl.constexpr, K_EPS: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(1) // (2048 // BLOCK)
    plane = (tl.program_id(1) % (2048 // BLOCK)) * BLOCK + tl.arange(0, BLOCK)
    low = (plane // 64) * 128 + plane % 64
    high = low + 64
    position, batch = row % 1280, row // 1280
    if BCAST:
        batch = 0
    c = cos + batch * COS_B + position * COS_T
    s = sin + batch * SIN_B + position * SIN_T
    if tl.program_id(0) == 0:
        _rotary_side(q, qm, qe, qmean, qg, qo, c, s, qstride, qslot, row, low, high,
                     plane % 64, 64, 64, Q_EPS)
    else:
        _rotary_side(k, km, ke, kmean, kg, ko, c, s, kstride, kslot, row, low, high,
                     plane % 64, 64, 64, K_EPS)


class _RotaryRestorePair(_ScalarWritePair):
    def __init__(self, attention, *, short_rank, paired_prefill):
        super().__init__(attention, short_rank=short_rank, paired_prefill=paired_prefill)
        self.rotary_input = self.rotary_output = None

    def normalized(self, hidden):
        if self.rotary_input is None:
            return super().normalized(hidden)
        self.rotary_output = self.rotated(hidden, self.rotary_input)
        return self.rotary_output

    def rotated(self, hidden, position_embeddings):
        cos, sin = position_embeddings
        if (hidden.shape != PREFILL or hidden.dtype != torch.bfloat16 or not hidden.is_contiguous()
                or cos.shape not in ((1, 1280, 128), (2, 1280, 128)) or sin.shape != cos.shape
                or cos.dtype != hidden.dtype or sin.dtype != hidden.dtype
                or cos.device != hidden.device or sin.device != hidden.device
                or cos.stride(-1) != 1 or sin.stride(-1) != 1):
            raise ValueError("The fused restoration requires native contiguous-column BF16 B2×1280 RoPE inputs")
        thin = tuple(F.linear(hidden, weight) for weight in self.weights)
        strides = tuple(value.shape[-1] for value in thin)
        rows, block = 2560, 512
        square = torch.empty_like(hidden, dtype=torch.float32)
        scratch = tuple(hidden.new_empty((2, 1280, 8), dtype=torch.float32) for _ in thin)
        _square_prefill_inputs[(rows, 4096 // block)](
            hidden, *thin, *strides, *self.active, square, *scratch, 4096, block, 8, enable_fp_fusion=False,
        )
        ranks = tuple(t.sum(-1) for t in scratch)
        diagonal = tuple(square @ d for d in self.diagonal)
        energy = tuple(hidden.new_empty((2, 1280)) for _ in thin)
        squares = tuple(torch.empty_like(hidden, dtype=torch.float32) for _ in thin)
        _energy_and_squares[(2, rows * 4096 // block)](
            *thin, *self.inverse, *ranks, *diagonal, *energy, *squares, *strides, *self.slots,
            4096, block, enable_fp_fusion=False,
        )
        means = tuple(t.mean(-1, keepdim=True) for t in squares)
        output = tuple(torch.empty_like(hidden) for _ in thin)
        planes = 256
        _rotary_restore[(2, rows * 2048 // planes)](
            *thin, *self.inverse, *energy, *means, *self.gain, *output, cos, sin, *strides, *self.slots,
            cos.stride(0), sin.stride(0), cos.stride(1), sin.stride(1), cos.shape[0] == 1,
            *self.eps, planes, enable_fp_fusion=False,
        )
        return output


class CompactOlmo3PrefillRotaryPairs(CompactOlmo3RMSScalarWritePairs):
    """Capture the prefilled rotation in Q/K and leave the native attention body intact."""

    @torch.inference_mode()
    def __init__(self, model, *, short_rank=True, paired_prefill=True):
        super().__init__(model, short_rank=short_rank, paired_prefill=paired_prefill)
        self.attentions = [layer.self_attn for layer in model.model.layers]
        self.pairs = [_RotaryRestorePair(attn, short_rank=short_rank, paired_prefill=paired_prefill)
                      for attn in self.attentions]
        if any(attention.head_dim != 128 or pair.width != 4096 or pair.input_width != 4096
               for attention, pair in zip(self.attentions, self.pairs, strict=True)):
            raise ValueError("The fused restoration requires the frozen OLMo3 head geometry")

    @contextmanager
    def active(self):
        pending = None
        original = modeling_olmo3.apply_rotary_pos_emb

        def enter(pair):
            def setup(_attention, args, kwargs):
                nonlocal pending
                hidden = args[0] if args else kwargs["hidden_states"]
                if hidden.shape != PREFILL:
                    return
                if pending is not None:
                    raise ValueError("An earlier attention call did not consume its rotated projections")
                pair.rotary_input = args[1] if len(args) > 1 else kwargs["position_embeddings"]
                pending = pair
            return setup

        def rotate(q, k, cos, sin, unsqueeze_dim=1):
            nonlocal pending
            if pending is None:
                return original(q, k, cos, sin, unsqueeze_dim)
            pair, pending = pending, None
            if (pair.rotary_output is None or unsqueeze_dim != 1
                    or cos is not pair.rotary_input[0] or sin is not pair.rotary_input[1]
                    or (q.data_ptr(), k.data_ptr()) != tuple(t.data_ptr() for t in pair.rotary_output)):
                raise ValueError("The native attention did not receive the already rotated compact projections")
            pair.rotary_input = pair.rotary_output = None
            return q, k

        with super().active(), ExitStack() as scope:
            scope.enter_context(patch.object(modeling_olmo3, "apply_rotary_pos_emb", rotate))
            for attention, pair in zip(self.attentions, self.pairs, strict=True):
                scope.callback(attention.register_forward_pre_hook(enter(pair), with_kwargs=True).remove)
            try:
                yield
                if pending is not None:
                    raise ValueError("A native attention prefill rotation was missed")
            finally:
                for pair in self.pairs:
                    pair.rotary_input = pair.rotary_output = None
