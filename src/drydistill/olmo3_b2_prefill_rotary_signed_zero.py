"""Preserve native RoPE's signed negation in compact BF16 restoration."""

from contextlib import contextmanager
from unittest.mock import patch

import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from . import olmo3_b2_prefill_rotary_restore as original
from .compact_decode_norm_batch import _restored_batch
from .olmo3_b2_prefill_rotary_restore import _bf16


@triton.jit
def _signed_side(thin, inverse, energy, mean, gain, out, cos, sin, stride, slot, row, low, high, position,
                 EPS: tl.constexpr):
    scale = libdevice.rsqrt(tl.load(mean + row) + EPS)
    low_value = _restored_batch(thin, inverse, energy, stride, slot, row, low).to(tl.float32)
    high_value = _restored_batch(thin, inverse, energy, stride, slot, row, high).to(tl.float32)
    a = _bf16(tl.load(gain + low) * (low_value * scale)).to(tl.float32)
    b = _bf16(tl.load(gain + high) * (high_value * scale)).to(tl.float32)
    # The native rotate_half negates by sign. Triton's unary negation uses
    # subtraction, whose +0 result differs from the negative of +0.
    negative_b = tl.cast(tl.cast(b, tl.int32, bitcast=True) ^ (-2147483648), tl.float32, bitcast=True)
    low_cos, high_cos = tl.load(cos + position).to(tl.float32), tl.load(cos + position + 64).to(tl.float32)
    low_sin, high_sin = tl.load(sin + position).to(tl.float32), tl.load(sin + position + 64).to(tl.float32)
    tl.store(out + row * 4096 + low,
             _bf16(a * low_cos).to(tl.float32) + _bf16(negative_b * low_sin).to(tl.float32))
    tl.store(out + row * 4096 + high,
             _bf16(b * high_cos).to(tl.float32) + _bf16(a * high_sin).to(tl.float32))


@triton.jit(do_not_specialize=["qstride", "kstride", "qslot", "kslot"])
def _signed_rotary_restore(q, k, qm, km, qe, ke, qmean, kmean, qg, kg, qo, ko, cos, sin,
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
        _signed_side(q, qm, qe, qmean, qg, qo, c, s, qstride, qslot, row, low, high, plane % 64, Q_EPS)
    else:
        _signed_side(k, km, ke, kmean, kg, ko, c, s, kstride, kslot, row, low, high, plane % 64, K_EPS)


@contextmanager
def use_signed_rotary_restore():
    """Use the verified signed-negation kernel during capture."""
    with patch.object(original, "_rotary_restore", _signed_rotary_restore):
        yield
