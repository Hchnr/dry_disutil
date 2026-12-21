"""Optional approximate compact K projection for native OLMo B2x1280 prefill."""

import torch
import torch.nn.functional as F

from .olmo3_b2_prefill_short_terms import _square_prefill_inputs
from .olmo3_b2_rms_scalar_write import (
    CompactOlmo3RMSScalarWritePairs,
    _energy_and_squares,
    _ScalarWritePair,
    _variance_restore,
)

PREFILL_SHAPE = (2, 1280, 4096)
ALIGNMENT = 64


class _PaddedKPair(_ScalarWritePair):
    def __init__(self, attention, *, short_rank, paired_prefill):
        super().__init__(attention, short_rank=short_rank, paired_prefill=paired_prefill)
        original = self.weights[1]
        extra = -original.shape[0] % ALIGNMENT
        self.padded_k = F.pad(original, (0, 0, 0, extra)) if extra else original
        self.new_allocation = self.padded_k.nbytes if extra else 0
        self.padding_bytes = extra * original.shape[-1] * original.element_size()

    def normalized(self, hidden):
        if hidden.shape != PREFILL_SHAPE:
            return super().normalized(hidden)
        thin = F.linear(hidden, self.weights[0]), F.linear(hidden, self.padded_k)
        # The restore maps and eight repair-row indexes address only logical K columns.
        # Supplying the physical row stride avoids a materialized crop.
        strides = tuple(value.stride(-2) for value in thin)
        rows, block, rank = hidden.shape[0] * hidden.shape[1], 512, 8
        square = torch.empty_like(hidden, dtype=torch.float32)
        scratch = tuple(hidden.new_empty((*hidden.shape[:2], rank), dtype=torch.float32) for _ in self.modules)
        _square_prefill_inputs[(rows, self.input_width // block)](
            hidden, *thin, *strides, *self.active, square, *scratch, self.input_width, block, rank,
            enable_fp_fusion=False,
        )
        ranks = tuple(t.sum(-1) for t in scratch)
        diagonal = tuple(square @ d for d in self.diagonal)
        energy = tuple(hidden.new_empty(hidden.shape[:2]) for _ in self.modules)
        squares = tuple(torch.empty_like(hidden, dtype=torch.float32) for _ in self.modules)
        grid = 2, rows * self.width // block
        _energy_and_squares[grid](
            *thin, *self.inverse, *ranks, *diagonal, *energy, *squares, *strides, *self.slots,
            self.width, block, enable_fp_fusion=False,
        )
        means = tuple(t.mean(-1, keepdim=True) for t in squares)
        output = tuple(torch.empty_like(hidden) for _ in self.modules)
        _variance_restore[grid](
            *thin, *self.inverse, *energy, *means, *self.gain, *output, *strides, *self.slots,
            self.width, block, *self.eps, enable_fp_fusion=False,
        )
        return output


class CompactOlmo3PaddedKPrefillPairs(CompactOlmo3RMSScalarWritePairs):
    """Reuse native coordinate math, retaining only the prefill K GEMM rounding change."""

    @torch.inference_mode()
    def __init__(self, model, *, short_rank=True, paired_prefill=True):
        if (model.training or model.device.type != "cuda" or model.config.model_type != "olmo3"
                or not short_rank or not paired_prefill):
            raise ValueError("Expected explicit approximate OLMo B2 evaluation")
        self.pairs = [_PaddedKPair(layer.self_attn, short_rank=True, paired_prefill=True)
                      for layer in model.model.layers]
        if any((pair.input_width, pair.width) != (4096, 4096) for pair in self.pairs):
            raise ValueError("Only 4096-wide compact OLMo projections are supported")
        self.stream = torch.cuda.current_stream(model.device)
        self.running = False

    def allocation(self):
        return {"derived_weight_bytes": sum(pair.new_allocation for pair in self.pairs),
                "zero_padding_bytes": sum(pair.padding_bytes for pair in self.pairs),
                "logical_physical_k_rows": [[pair.weights[1].shape[0], pair.padded_k.shape[0]]
                                            for pair in self.pairs]}
