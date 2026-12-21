"""Optional B1 multi-token compact OLMo 3 restore and RMS writeback."""

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from .compact_decode_norm import _NormPair
from .compact_decode_norm_batch import _restored_batch
from .compact_olmo3_decode_norm import CompactOlmo3DecodeNormPairs


@triton.jit(do_not_specialize=["qstride", "kstride", "qslot", "kslot"])
def _paired_prefill_squares(q, k, qm, km, qe, ke, qout, kout, qstride, kstride, qslot, kslot,
                            WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    index = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    row, column = index // WIDTH, index % WIDTH
    if tl.program_id(0) == 0:
        value = _restored_batch(q, qm, qe, qstride, qslot, row, column).to(tl.float32)
        tl.store(qout + index, value * value)
    else:
        value = _restored_batch(k, km, ke, kstride, kslot, row, column).to(tl.float32)
        tl.store(kout + index, value * value)


@triton.jit(do_not_specialize=["qstride", "kstride", "qslot", "kslot"])
def _paired_prefill_write(q, k, qm, km, qe, ke, qs, ks, qg, kg, qout, kout,
                          qstride, kstride, qslot, kslot, WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    index = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    row, column = index // WIDTH, index % WIDTH
    if tl.program_id(0) == 0:
        value = _restored_batch(q, qm, qe, qstride, qslot, row, column).to(tl.float32)
        normalized = value * tl.load(qs + row)
        tl.store(qout + index, tl.load(qg + column) * normalized)
    else:
        value = _restored_batch(k, km, ke, kstride, kslot, row, column).to(tl.float32)
        normalized = value * tl.load(ks + row)
        tl.store(kout + index, tl.load(kg + column) * normalized)


class _PrefillNormPair(_NormPair):
    def normalized(self, hidden):
        square = hidden.float().square()
        thin = tuple(F.linear(hidden, w) for w in self.weights)
        energy = []
        for value, keep, diagonal in zip(thin, self.active, self.diagonal, strict=True):
            lowrank = value[..., keep:].float().square().sum(-1)
            energy.append((lowrank + (square @ diagonal)).sqrt().to(hidden.dtype))

        shape = (1, hidden.shape[1], self.width)
        strides = tuple(value.shape[-1] for value in thin)
        squares = tuple(hidden.new_empty(shape, dtype=torch.float32) for _ in self.modules)
        block = 512
        grid = (2, shape[1] * self.width // block)
        _paired_prefill_squares[grid](
            *thin, *self.inverse, *energy, *squares, *strides, *self.slots,
            self.width, block, enable_fp_fusion=False,
        )
        scale = tuple((value.mean(-1, keepdim=True) + eps).rsqrt()
                      for value, eps in zip(squares, self.eps, strict=True))
        out = tuple(hidden.new_empty(shape) for _ in self.modules)
        _paired_prefill_write[grid](
            *thin, *self.inverse, *energy, *scale, *self.gain, *out, *strides, *self.slots,
            self.width, block, enable_fp_fusion=False,
        )
        return out

    def project_q(self, hidden):
        self.pending = self.normalized_q = self.normalized_k = None
        if (hidden.ndim != 3 or hidden.shape[0] != 1 or hidden.shape[1] <= 1
                or hidden.shape[2] != self.input_width or hidden.dtype != torch.bfloat16
                or hidden.device != self.device or not hidden.is_contiguous()):
            return self.forwards[0](hidden)
        self.normalized_q, key = self.normalized(hidden)
        self.pending = (hidden, key)
        return self.normalized_q


class CompactOlmo3PrefillNormPairs(CompactOlmo3DecodeNormPairs):
    """Apply the paired restore and arithmetic only in a serialized B1 prefill scope."""

    @torch.inference_mode()
    def __init__(self, model):
        if model.training or model.device.type != "cuda" or model.config.model_type != "olmo3":
            raise ValueError("Expected an evaluation OLMo 3 CUDA model")
        self.pairs = [_PrefillNormPair(layer.self_attn, one_kernel=False) for layer in model.model.layers]
        self.stream = torch.cuda.current_stream(model.device)
        self.running = False
        self.resident_extra_bytes = sum(
            tensor.numel() * tensor.element_size()
            for pair in self.pairs
            for tensor in (*pair.diagonal, *pair.inverse, *pair.gain)
        )
