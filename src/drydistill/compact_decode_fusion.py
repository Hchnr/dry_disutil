"""Optional one-token paired Q/K restoration for fixed-width CUDA decoding."""

from contextlib import contextmanager

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from .query_compact import CompactProjection


@triton.jit
def _restore_pair(q, k, qmap, kmap, qe, ke, qo, ko, Q_SLOT: tl.constexpr,
                  K_SLOT: tl.constexpr, WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    index = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    valid = index < WIDTH
    if tl.program_id(0) == 0:
        source = tl.load(qmap + index, valid, -1)
        value = tl.load(q + source, valid & (source >= 0), 0)
        out = tl.where(index == Q_SLOT, tl.load(qe), value)
        tl.store(qo + index, out, valid)
    else:
        source = tl.load(kmap + index, valid, -1)
        value = tl.load(k + source, valid & (source >= 0), 0)
        out = tl.where(index == K_SLOT, tl.load(ke), value)
        tl.store(ko + index, out, valid)


class _Pair:
    def __init__(self, q, k):
        self.modules = (q,k)
        if any(not isinstance(m,CompactProjection) or not m.diagonal or m.rank < 1 for m in self.modules):
            raise ValueError("These paired decode projections require the original diagonal RMS repair")
        q_weight, k_weight = (m.weight for m in self.modules)
        if (q_weight.dtype != torch.bfloat16 or q_weight.device.type != "cuda"
            or (q_weight.shape[1],q_weight.dtype,q_weight.device,q.out_features)
            != (k_weight.shape[1],k_weight.dtype,k_weight.device,k.out_features)):
            raise ValueError("Expected matching native BF16 CUDA Q/K widths")
        self.width = q.out_features
        self.input_width = q_weight.shape[1]
        self.device = q_weight.device
        self.active = tuple(m.keep.numel() for m in self.modules)
        self.slots = tuple(m.energy_slot for m in self.modules)
        self.forwards = tuple(m.forward for m in self.modules)
        self.diagonal = tuple(m.weight[-1].float().square() for m in self.modules)
        self.weights = tuple(m.weight[:-1] for m in self.modules)
        self.inverse = []
        for m,n in zip(self.modules,self.active,strict=True):
            inverse = torch.full((self.width,),-1,device=m.weight.device,dtype=torch.int32)
            inverse[m.keep] = torch.arange(n,device=inverse.device,dtype=inverse.dtype)
            self.inverse.append(inverse)
        self.pending = None

    def q(self, hidden):
        self.pending = None
        if (hidden.shape != (1,1,self.input_width) or hidden.dtype != torch.bfloat16 or hidden.device != self.device
            or not hidden.is_contiguous()):
            return self.forwards[0](hidden)
        thin = tuple(F.linear(hidden,w) for w in self.weights)
        # Keep each existing rank sum, diagonal dot, sqrt and BF16 conversion.
        square = hidden.float().square()
        energy = []
        for x,n,d in zip(thin,self.active,self.diagonal,strict=True):
            rank = x[...,n:].float().square().sum(-1)
            repair = rank + (square @ d)
            energy.append(repair.sqrt().to(hidden.dtype))
        result = tuple(hidden.new_empty((1,1,self.width)) for _ in self.modules)
        _restore_pair[(2,triton.cdiv(self.width,512))](
            *thin,*self.inverse,*energy,*result,*self.slots,self.width,512,
        )
        self.pending = (hidden,result[1])
        return result[0]

    def k(self, hidden):
        work,self.pending = self.pending,None
        if work is not None and work[0] is hidden:
            return work[1]
        return self.forwards[1](hidden)


class CompactDecodePairs:
    """Share B1 row restoration while retaining the original Q/K GEMVs."""

    @torch.inference_mode()
    def __init__(self, model):
        if model.training or model.device.type != "cuda":
            raise ValueError("Only serialized CUDA inference may opt in")
        self.pairs = [_Pair(layer.self_attn.q_proj,layer.self_attn.k_proj)
                      for layer in model.model.layers]
        self.resident_extra_bytes = sum(
            t.numel()*t.element_size() for pair in self.pairs for t in (*pair.diagonal,*pair.inverse)
        )
        self.stream = torch.cuda.current_stream(model.device)
        self.active_now = False

    @contextmanager
    def active(self):
        if self.active_now or torch.cuda.current_stream() != self.stream:
            raise ValueError("Decode pairing must be serialized on its construction stream")
        for pair in self.pairs:
            if any(m.forward != f for m,f in zip(pair.modules,pair.forwards,strict=True)):
                raise ValueError("A compact projection already has a different active runtime")
        self.active_now = True
        try:
            for pair in self.pairs:
                pair.modules[0].forward,pair.modules[1].forward = pair.q,pair.k
            yield
        finally:
            for pair in self.pairs:
                pair.modules[0].forward,pair.modules[1].forward = pair.forwards
                pair.pending = None
            self.active_now = False
