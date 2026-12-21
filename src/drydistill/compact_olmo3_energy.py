"""Optional exact energy-slot materialization inside B1 restored Q/K squares."""

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from .compact_decode_norm import _NormPair, _paired_normalize, _restored
from .compact_olmo3_decode_norm import CompactOlmo3DecodeNormPairs


@triton.jit
def _write_energy_squares(thin, inverse, raw_energy, energy_out, squares, slot, block, index):
    energy = tl.cast(tl.sqrt_rn(tl.load(raw_energy)), tl.bfloat16, fp_downcast_rounding="rtne")
    if tl.program_id(1) == slot // block:
        tl.store(energy_out, energy)
    row = _restored(thin, inverse, energy, slot, index).to(tl.float32)
    tl.store(squares + index, row * row)


@triton.jit(do_not_specialize=["qslot", "kslot"])
def _paired_energy_squares(q, k, qmap, kmap, qraw, kraw, qe, ke, squares, qslot, kslot,
                           WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    index = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    if tl.program_id(0) == 0:
        _write_energy_squares(q, qmap, qraw, qe, squares, qslot, BLOCK, index)
    else:
        _write_energy_squares(k, kmap, kraw, ke, squares + WIDTH, kslot, BLOCK, index)


class _EnergyPair(_NormPair):
    def normalized(self, hidden):
        thin = tuple(F.linear(hidden, w) for w in self.weights)
        square = hidden.float().square()
        raw_energy = []
        for weight, keep, diagonal in zip(thin, self.active, self.diagonal, strict=True):
            lowrank = weight[..., keep:].float().square().sum(-1)
            raw_energy.append(lowrank + (square @ diagonal))

        energy = tuple(hidden.new_empty((1, 1)) for _ in self.modules)
        pow_rows = hidden.new_empty((2, 1, 1, self.width), dtype=torch.float32)
        grid = 2, self.width // 512
        _paired_energy_squares[grid](
            *thin, *self.inverse, *raw_energy, *energy, pow_rows, *self.slots, self.width, 512,
            enable_fp_fusion=False,
        )

        scales = [(row.mean(-1, keepdim=True) + eps).rsqrt()
                  for row, eps in zip(pow_rows, self.eps, strict=True)]
        out = tuple(hidden.new_empty((1, 1, self.width)) for _ in self.modules)
        _paired_normalize[grid](
            *thin, *self.inverse, *energy, *scales, *self.gain, *out, *self.slots, 512,
            enable_fp_fusion=False,
        )
        return out


class CompactOlmo3EnergyPairs(CompactOlmo3DecodeNormPairs):
    """Keep native reductions and fold each energy slot's sqrt and cast into the row kernel."""

    @torch.inference_mode()
    def __init__(self, model):
        if model.training or model.device.type != "cuda" or model.config.model_type != "olmo3":
            raise ValueError("Expected an evaluation OLMo 3 CUDA model")
        self.pairs = [_EnergyPair(layer.self_attn, one_kernel=False) for layer in model.model.layers]
        self.stream = torch.cuda.current_stream(model.device)
        self.running = False
        self.resident_extra_bytes = sum(
            tensor.numel() * tensor.element_size()
            for pair in self.pairs
            for tensor in (*pair.diagonal, *pair.inverse, *pair.gain)
        )
