"""Opt-in B1 paired Q/K restoration and RMS normalization for compact OLMo 2."""

from contextlib import contextmanager

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from .compact_decode_fusion import _Pair


@triton.jit
def _restored(thin, inverse, energy, slot, index):
    source = tl.load(inverse + index)
    projected = tl.load(thin + source, source >= 0, 0)
    return tl.where(index == slot, energy, projected)


@triton.jit
def _repair_and_normalize(hidden, thin, inverse, diagonal, gain, out,
                          keep, rank_count, slot, eps, WIDTH: tl.constexpr, MAX_RANK: tl.constexpr):
    index = tl.arange(0, WIDTH)
    values = tl.load(hidden + index).to(tl.float32)
    square = values * values
    diag = tl.sum(square * tl.load(diagonal + index), 0)
    ri = tl.arange(0, MAX_RANK)
    remainder = tl.load(thin + keep + ri, ri < rank_count, 0).to(tl.float32)
    energy = tl.sqrt(tl.sum(remainder * remainder, 0) + diag).to(tl.bfloat16)
    row = _restored(thin, inverse, energy, slot, index).to(tl.float32)
    scale = tl.rsqrt(tl.sum(row * row, 0) / WIDTH + eps)
    scaled = row * scale
    tl.store(out + index, tl.load(gain + index) * scaled)


@triton.jit(do_not_specialize=["qkeep", "kkeep", "qrank", "krank", "qslot", "kslot"])
def _paired_one_kernel(hidden, q, k, qmap, kmap, qd, kd, qg, kg, qo, ko,
                       qkeep, kkeep, qrank, krank, qslot, kslot, qeps: tl.constexpr, keps: tl.constexpr,
                       WIDTH: tl.constexpr, MAX_RANK: tl.constexpr):
    if tl.program_id(0) == 0:
        _repair_and_normalize(hidden,q,qmap,qd,qg,qo,qkeep,qrank,qslot,qeps,WIDTH,MAX_RANK)
    else:
        _repair_and_normalize(hidden,k,kmap,kd,kg,ko,kkeep,krank,kslot,keps,WIDTH,MAX_RANK)


@triton.jit(do_not_specialize=["qslot", "kslot"])
def _paired_squares(q, k, qmap, kmap, qe, ke, squares, qslot, kslot, WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    index = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    if tl.program_id(0) == 0:
        value = _restored(q,qmap,tl.load(qe),qslot,index).to(tl.float32)
        tl.store(squares+index,value*value)
    else:
        value = _restored(k,kmap,tl.load(ke),kslot,index).to(tl.float32)
        tl.store(squares+WIDTH+index,value*value)


@triton.jit(do_not_specialize=["qslot", "kslot"])
def _paired_normalize(q, k, qmap, kmap, qe, ke, qs, ks, qg, kg, qo, ko, qslot, kslot, BLOCK: tl.constexpr):
    index = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    if tl.program_id(0) == 0:
        row = _restored(q,qmap,tl.load(qe),qslot,index).to(tl.float32)
        scaled = row * tl.load(qs)
        tl.store(qo + index, tl.load(qg + index) * scaled)
    else:
        row = _restored(k,kmap,tl.load(ke),kslot,index).to(tl.float32)
        scaled = row * tl.load(ks)
        tl.store(ko + index, tl.load(kg + index) * scaled)


class _NormPair(_Pair):
    def __init__(self, attention, one_kernel):
        super().__init__(attention.q_proj,attention.k_proj)
        self.norms = (attention.q_norm,attention.k_norm)
        self.norm_forwards = tuple(m.forward for m in self.norms)
        self.gain = tuple(m.weight.float() for m in self.norms)
        self.eps = tuple(m.variance_epsilon for m in self.norms)
        self.ranks = tuple(m.rank-1 for m in self.modules)
        self.one_kernel = one_kernel
        self.normalized_q = self.normalized_k = None
        if self.width != 4096 or self.input_width != self.width or max(self.ranks) >= 64:
            raise ValueError("The fused Q/K benchmark requires its original 4096-wide OLMo 2 layers")

    def direct(self, hidden):
        q, k = super().q(hidden),super().k(hidden)
        return self.norm_forwards[0](q),self.norm_forwards[1](k)

    def normalized(self, hidden):
        thin = tuple(F.linear(hidden,w) for w in self.weights)
        out = tuple(hidden.new_empty((1,1,self.width)) for _ in self.modules)
        if self.one_kernel:
            _paired_one_kernel[(2,)](
                hidden,*thin,*self.inverse,*self.diagonal,*self.gain,*out,*self.active,*self.ranks,*self.slots,
                *self.eps,self.width,64,num_warps=8,enable_fp_fusion=False,
            )
            return out
        # Preserve the original FP32 repair operations and BF16 energy store.
        square = hidden.float().square()
        energy = []
        for weight,keep,diagonal in zip(thin,self.active,self.diagonal,strict=True):
            lowrank = weight[...,keep:].float().square().sum(-1)
            energy.append((lowrank + (square @ diagonal)).sqrt().to(hidden.dtype))
        pow_rows = hidden.new_empty((2,1,1,self.width),dtype=torch.float32)
        grid = 2,self.width//512
        _paired_squares[grid](*thin,*self.inverse,*energy,pow_rows,*self.slots,self.width,512)
        scales = [(row.mean(-1,keepdim=True)+eps).rsqrt() for row,eps in zip(pow_rows,self.eps,strict=True)]
        _paired_normalize[grid](*thin,*self.inverse,*energy,*scales,*self.gain,*out,*self.slots,512,enable_fp_fusion=False)
        return out

    def project_q(self, hidden):
        self.pending = self.normalized_q = self.normalized_k = None
        if (hidden.shape != (1,1,self.input_width) or hidden.dtype != torch.bfloat16 or hidden.device != self.device
            or not hidden.is_contiguous()):
            return self.forwards[0](hidden)
        q,k = self.normalized(hidden)
        self.normalized_q = q
        self.pending = (hidden,k)
        return q

    def project_k(self, hidden):
        work,self.pending = self.pending,None
        if work is not None and work[0] is hidden:
            self.normalized_k = work[1]
            return self.normalized_k
        return self.forwards[1](hidden)

    def norm_q(self, value):
        expected,self.normalized_q = self.normalized_q,None
        return value if expected is value else self.norm_forwards[0](value)

    def norm_k(self, value):
        expected,self.normalized_k = self.normalized_k,None
        return value if expected is value else self.norm_forwards[1](value)


class CompactDecodeNormPairs:
    """Pair complete Q/K projection plus RMSNorm only during an OLMo 2 graph capture."""

    @torch.inference_mode()
    def __init__(self, model, *, one_kernel):
        if model.training or model.device.type != "cuda" or model.config.model_type != "olmo2":
            raise ValueError("Expected the evaluation OLMo 2 CUDA model")
        self.pairs = [_NormPair(layer.self_attn,one_kernel) for layer in model.model.layers]
        self.stream = torch.cuda.current_stream(model.device)
        self.running = False
        self.resident_extra_bytes = sum(
            t.numel()*t.element_size() for pair in self.pairs
            for t in (*pair.diagonal,*pair.inverse,*pair.gain)
        )

    @contextmanager
    def active(self):
        if self.running or torch.cuda.current_stream() != self.stream:
            raise ValueError("This optional capture must be serialized on its original CUDA stream")
        for pair in self.pairs:
            if any(m.forward != f for m,f in zip(pair.modules+pair.norms,pair.forwards+pair.norm_forwards,strict=True)):
                raise ValueError("A compact projection or RMSNorm already has an active runtime")
        self.running = True
        try:
            for pair in self.pairs:
                pair.modules[0].forward,pair.modules[1].forward = pair.project_q,pair.project_k
                pair.norms[0].forward,pair.norms[1].forward = pair.norm_q,pair.norm_k
            yield
        finally:
            for pair in self.pairs:
                pair.modules[0].forward,pair.modules[1].forward = pair.forwards
                pair.norms[0].forward,pair.norms[1].forward = pair.norm_forwards
                pair.pending = pair.normalized_q = pair.normalized_k = None
            self.running = False
