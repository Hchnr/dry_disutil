"""Schedule native compact Q and K GEMMs on two streams in one OLMo prefill graph."""

import torch
import torch.nn.functional as F

from .olmo3_b2_prefill_short_terms import _square_prefill_inputs
from .olmo3_b2_rms_scalar_write import (
    CompactOlmo3RMSScalarWritePairs,
    _energy_and_squares,
    _ScalarWritePair,
    _variance_restore,
)

EXACT_PREFILL_SHAPE = (2, 1280, 4096)


class _ConcurrentPrefillPair(_ScalarWritePair):
    def __init__(self, attention, aux):
        super().__init__(attention, short_rank=True, paired_prefill=True)
        self.aux = aux

    def thin_projections(self, hidden):
        caller = torch.cuda.current_stream(hidden.device)
        if caller == self.aux:
            raise ValueError("Compact Q's auxiliary stream must differ from the caller")
        self.aux.wait_stream(caller)
        with torch.cuda.stream(self.aux):
            q = F.linear(hidden, self.weights[0])
        k = F.linear(hidden, self.weights[1])
        caller.wait_stream(self.aux)
        q.record_stream(caller)
        return q, k

    def normalized(self, hidden):
        if hidden.shape != EXACT_PREFILL_SHAPE:
            return super().normalized(hidden)
        thin = self.thin_projections(hidden)
        strides = tuple(value.shape[-1] for value in thin)
        rows = hidden.shape[0] * hidden.shape[1]
        block, rank = 512, 8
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


class CompactOlmo3ConcurrentPrefillPairs(CompactOlmo3RMSScalarWritePairs):
    """Retain all original BF16 GEMMs and combine them with one unchanged restore."""

    @torch.inference_mode()
    def __init__(self, model, *, short_rank=True, paired_prefill=True):
        if (model.training or model.device.type != "cuda" or model.config.model_type != "olmo3"
                or not short_rank or not paired_prefill):
            raise ValueError("Expected original exact OLMo B2 inference")
        self.aux = torch.cuda.Stream(device=model.device)
        self.pairs = [_ConcurrentPrefillPair(layer.self_attn, self.aux) for layer in model.model.layers]
        if any((pair.input_width, pair.width) != (4096, 4096) for pair in self.pairs):
            raise ValueError("Expected registered compact projection geometry")
        self.stream = torch.cuda.current_stream(model.device)
        self.running = False
