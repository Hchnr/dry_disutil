"""Pair exact compact OLMo 3 prefill restoration without replacing RMSNorm."""

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from .compact_projection_prefill import CompactPrefillRows, _PrefillPair
from .query_compact import CompactProjection


@triton.jit
def _restore_side(thin, inverse, raw_energy, out, stride, slot, row, column, index):
    source = tl.load(inverse + column)
    activation = tl.load(thin + row * stride + source, source >= 0, other=0)
    # Materialize the very same BF16 carrier that the original Q/K norm reads.
    energy = tl.cast(tl.sqrt_rn(tl.load(raw_energy + row)), tl.bfloat16, fp_downcast_rounding="rtne")
    tl.store(out + index, tl.where(column == slot, energy, activation))


@triton.jit(do_not_specialize=["qstride", "kstride", "qslot", "kslot"])
def _pair_restore(q, k, qmap, kmap, qraw, kraw, qout, kout, qstride, kstride, qslot, kslot,
                  WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    index = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    row, column = index // WIDTH, index % WIDTH
    if tl.program_id(0) == 0:
        _restore_side(q, qmap, qraw, qout, qstride, qslot, row, column, index)
    else:
        _restore_side(k, kmap, kraw, kout, kstride, kslot, row, column, index)


class _PairRestore(_PrefillPair):
    def __init__(self, query, key):
        super().__init__(query, key)
        self.sides = self.query, self.key
        self.width = query.out_features
        if self.width != key.out_features or self.width % 512 or not all(
            layer.rank > 1 and layer.diagonal for layer in (query, key)
        ):
            raise ValueError("Expected equal restored widths with diagonal and low-rank repair")

    def project_q(self, hidden):
        self.pending = None
        if hidden.shape[0] != 1 or not all(side.supports(hidden) for side in self.sides):
            return self.query.eager(hidden)
        square = hidden.float().square()
        thin = tuple(F.linear(hidden, side.module.weight[:-1]) for side in self.sides)
        raw = tuple(
            value[..., side.active:].float().square().sum(-1) + square @ side.diagonal
            for value, side in zip(thin, self.sides, strict=True)
        )
        out = tuple(hidden.new_empty((*hidden.shape[:-1], self.width)) for _ in self.sides)
        block = 512
        with torch.cuda.device(hidden.device):
            _pair_restore[(2, hidden.shape[1] * self.width // block)](
                *thin, *(side.inverse for side in self.sides), *raw, *out,
                *(value.shape[-1] for value in thin), *(side.module.energy_slot for side in self.sides),
                self.width, block, enable_fp_fusion=False,
            )
        self.pending = hidden, out[1]
        return out[0]

    def project_k(self, hidden):
        pending, self.pending = self.pending, None
        if pending is not None and pending[0] is hidden:
            return pending[1]
        return self.key.forward(hidden) if self.key.supports(hidden) else self.key.eager(hidden)


class CompactOlmo3PrefillPairRestore(CompactPrefillRows):
    """Opt-in paired B1 prefill while preserving an active legacy decode fallback."""

    @torch.inference_mode()
    def __init__(self, model):
        if model.training or model.device.type != "cuda" or model.config.model_type != "olmo3":
            raise ValueError("Expected an evaluation OLMo 3 CUDA model")
        self.device = model.device
        self.stream = torch.cuda.current_stream(self.device)
        self.running = False
        self.pairs = []
        for layer in model.model.layers:
            q, k = layer.self_attn.q_proj, layer.self_attn.k_proj
            if not isinstance(q, CompactProjection) or not isinstance(k, CompactProjection):
                raise ValueError("Expected compact Q/K in every layer")
            self.pairs.append(_PairRestore(q, k))
        devices = dict.fromkeys(proj.module.weight.device for pair in self.pairs for proj in pair.sides)
        self.streams = {device: torch.cuda.current_stream(device) for device in devices}
