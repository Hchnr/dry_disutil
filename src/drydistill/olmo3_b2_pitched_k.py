"""Optional native-width compact K GEMM with an aligned staging pitch."""

import torch
import torch.nn.functional as F

from .olmo3_b2_concurrent_prefill import EXACT_PREFILL_SHAPE
from .olmo3_b2_prefill_short_terms import _square_prefill_inputs
from .olmo3_b2_rms_scalar_write import (
    CompactOlmo3RMSScalarWritePairs,
    _energy_and_squares,
    _ScalarWritePair,
    _variance_restore,
)

ALIGNMENT = 64


def pitch_for(width):
    return width + (-width % ALIGNMENT)


def pitched_mm(hidden, k_weight, storage, stride):
    rows = hidden.shape[0] * hidden.shape[1]
    out = storage.as_strided((rows, k_weight.shape[0]), (stride, 1))
    torch.mm(hidden.flatten(0, 1), k_weight.T, out=out)
    return out.unflatten(0, hidden.shape[:2])


def normalized_from_thin(pair, hidden, thin):
    strides = tuple(value.stride(-2) for value in thin)
    rows, block, rank = hidden.shape[0] * hidden.shape[1], 512, 8
    square = torch.empty_like(hidden, dtype=torch.float32)
    scratch = tuple(hidden.new_empty((*hidden.shape[:2], rank), dtype=torch.float32) for _ in pair.modules)
    _square_prefill_inputs[(rows, pair.input_width // block)](
        hidden, *thin, *strides, *pair.active, square, *scratch, pair.input_width, block, rank,
        enable_fp_fusion=False,
    )
    ranks = tuple(t.sum(-1) for t in scratch)
    diagonal = tuple(square @ d for d in pair.diagonal)
    energy = tuple(hidden.new_empty(hidden.shape[:2]) for _ in pair.modules)
    squares = tuple(torch.empty_like(hidden, dtype=torch.float32) for _ in pair.modules)
    grid = 2, rows * pair.width // block
    _energy_and_squares[grid](
        *thin, *pair.inverse, *ranks, *diagonal, *energy, *squares, *strides, *pair.slots,
        pair.width, block, enable_fp_fusion=False,
    )
    means = tuple(t.mean(-1, keepdim=True) for t in squares)
    output = tuple(torch.empty_like(hidden) for _ in pair.modules)
    _variance_restore[grid](
        *thin, *pair.inverse, *energy, *means, *pair.gain, *output, *strides, *pair.slots,
        pair.width, block, *pair.eps, enable_fp_fusion=False,
    )
    return output


class _PitchedKPair(_ScalarWritePair):
    def __init__(self, attention, storage):
        super().__init__(attention, short_rank=True, paired_prefill=True)
        self.storage = storage
        self.k_pitch = pitch_for(self.weights[1].shape[0])

    def normalized(self, hidden):
        if hidden.shape != EXACT_PREFILL_SHAPE:
            return super().normalized(hidden)
        q = F.linear(hidden, self.weights[0])
        k = pitched_mm(hidden, self.weights[1], self.storage, self.k_pitch)
        return normalized_from_thin(self, hidden, (q, k))


class CompactOlmo3PitchedKPrefillPairs(CompactOlmo3RMSScalarWritePairs):
    """Use one staging arena with serial execution, retaining original logical widths."""

    @torch.inference_mode()
    def __init__(self, model, *, short_rank=True, paired_prefill=True):
        if (model.training or model.device.type != "cuda" or model.config.model_type != "olmo3"
                or not short_rank or not paired_prefill):
            raise ValueError("Expected evaluation OLMo with short-rank paired projections")
        projections = [layer.self_attn for layer in model.model.layers]
        largest = max(pitch_for(layer.k_proj.weight.shape[0] - 1) for layer in projections)
        self.arena = projections[0].k_proj.weight.new_empty((2 * 1280 * largest,))
        self.pairs = [_PitchedKPair(layer, self.arena) for layer in projections]
        if any((pair.input_width, pair.width) != (4096, 4096) for pair in self.pairs):
            raise ValueError("Unsupported pitched restoration geometry")
        self.stream = torch.cuda.current_stream(model.device)
        self.running = False
