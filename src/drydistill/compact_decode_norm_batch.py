"""Experiment with exact paired Q/K restoration for two simultaneous decode rows."""

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from .compact_decode_norm import CompactDecodeNormPairs, _NormPair


@triton.jit
def _restored_batch(thin, inverse, energy, stride, slot, row, index):
    source = tl.load(inverse + index)
    projected = tl.load(thin + row * stride + source, source >= 0, 0)
    return tl.where(index == slot, tl.load(energy + row), projected)


@triton.jit(do_not_specialize=["qstride", "kstride", "qslot", "kslot"])
def _square_both(q, k, qm, km, qe, ke, squares, qstride, kstride, qslot, kslot,
                 BATCH: tl.constexpr, WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    side = tl.program_id(0)
    row = tl.program_id(1)
    index = tl.program_id(2) * BLOCK + tl.arange(0, BLOCK)
    if side == 0:
        values = _restored_batch(q,qm,qe,qstride,qslot,row,index).to(tl.float32)
    else:
        values = _restored_batch(k,km,ke,kstride,kslot,row,index).to(tl.float32)
    tl.store(squares + (side*BATCH+row)*WIDTH + index, values*values)


@triton.jit(do_not_specialize=["qstride", "kstride", "qslot", "kslot"])
def _normalize_both(q, k, qm, km, qe, ke, qs, ks, qg, kg, qo, ko, qstride, kstride, qslot, kslot,
                    WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(1)
    index = tl.program_id(2) * BLOCK + tl.arange(0, BLOCK)
    if tl.program_id(0) == 0:
        values = _restored_batch(q,qm,qe,qstride,qslot,row,index).to(tl.float32)
        scaled = values * tl.load(qs + row)
        tl.store(qo + row*WIDTH + index, tl.load(qg + index) * scaled)
    else:
        values = _restored_batch(k,km,ke,kstride,kslot,row,index).to(tl.float32)
        scaled = values * tl.load(ks + row)
        tl.store(ko + row*WIDTH + index, tl.load(kg + index) * scaled)


class _BatchPair(_NormPair):
    def __init__(self, attention, joint_reductions):
        super().__init__(attention, one_kernel=False)
        self.batch = 2
        self.joint_reductions = joint_reductions
        if self.eps[0] != self.eps[1]:
            raise ValueError("Expected shared native Q/K variance epsilon")

    def direct(self, hidden):
        q, k = [forward(hidden) for forward in self.forwards]
        return self.norm_forwards[0](q), self.norm_forwards[1](k)

    def normalized(self, hidden):
        thin = tuple(F.linear(hidden, w) for w in self.weights)
        square = hidden.float().square()
        energy = tuple(
            ((x[..., n:].float().square().sum(-1)) + (square @ diagonal)).sqrt().to(hidden.dtype)
            for x, n, diagonal in zip(thin, self.active, self.diagonal, strict=True)
        )
        restored = hidden.new_empty((2, self.batch, 1, self.width), dtype=torch.float32)
        out = tuple(torch.empty_like(hidden) for _ in self.modules)
        stride = tuple(x.shape[-1] for x in thin)
        grid = 2, self.batch, self.width//512
        _square_both[grid](
            *thin, *self.inverse, *energy, restored, *stride, *self.slots, self.batch, self.width, 512,
        )
        if self.joint_reductions:
            scales = (restored.mean(-1, keepdim=True) + self.eps[0]).rsqrt().unbind(0)
        else:
            scales = tuple(
                (row.mean(-1,keepdim=True)+eps).rsqrt()
                for row,eps in zip(restored,self.eps,strict=True)
            )
        _normalize_both[grid](
            *thin, *self.inverse, *energy, *scales, *self.gain, *out, *stride, *self.slots,
            self.width, 512, enable_fp_fusion=False,
        )
        return out

    def project_q(self, hidden):
        self.pending = self.normalized_q = self.normalized_k = None
        if (hidden.shape != (self.batch,1,self.input_width) or hidden.dtype != torch.bfloat16 or hidden.device != self.device
            or not hidden.is_contiguous()):
            return self.forwards[0](hidden)
        q,k = self.normalized(hidden)
        self.normalized_q = q
        self.pending = (hidden,k)
        return q


class CompactDecodeNormBatch(CompactDecodeNormPairs):
    """The B2 restore-and-normalize candidate, scoped to one graph capture."""

    @torch.inference_mode()
    def __init__(self, model, *, joint_reductions):
        if model.training or model.device.type != "cuda" or model.config.model_type != "olmo2":
            raise ValueError("Expected the evaluation CUDA OLMo 2 instance")
        self.pairs = [_BatchPair(layer.self_attn,joint_reductions) for layer in model.model.layers]
        self.stream = torch.cuda.current_stream(model.device)
        self.running = False
        self.resident_extra_bytes = sum(
            t.numel()*t.element_size() for pair in self.pairs for t in (*pair.diagonal,*pair.inverse,*pair.gain)
        )
