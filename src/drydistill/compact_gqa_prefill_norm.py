"""Restore compact GQA prefill rows at the native RMSNorm output boundary."""

from contextlib import ExitStack, contextmanager
from functools import partial
from unittest.mock import patch

import torch
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _restored(thin, inverse, carrier, index, stride, slot, WIDTH: tl.constexpr):
    row, col = index // WIDTH, index % WIDTH
    src = tl.load(inverse + col)
    live = tl.load(thin + row * stride + src, src >= 0, other=0)
    energy = tl.load(carrier + row, col == slot, other=0)
    return tl.where(col == slot, energy, live).to(tl.float32), row, col


@triton.jit
def _side(thin, inverse, carrier, rms, gain, out, index, stride, slot,
          WIDTH: tl.constexpr, WRITE: tl.constexpr):
    value, row, col = _restored(thin, inverse, carrier, index, stride, slot, WIDTH)
    if WRITE:
        value = value * tl.load(rms + row)
        value = tl.load(gain + col).to(tl.float32) * value
    else:
        value = value * value
    tl.store(out + index, value)


@triton.jit(do_not_specialize=["q_tiles", "q_stride", "k_stride", "q_slot", "k_slot"])
def _restore_pair(q, k, q_inverse, k_inverse, q_carrier, k_carrier, q_rms, k_rms, q_gain, k_gain, q_out, k_out,
                  q_tiles, q_stride, k_stride, q_slot, k_slot,
                  Q: tl.constexpr, K: tl.constexpr, BLOCK: tl.constexpr, WRITE: tl.constexpr):
    tile = tl.program_id(0)
    block = tl.arange(0, BLOCK)
    if tile < q_tiles:
        _side(q, q_inverse, q_carrier, q_rms, q_gain, q_out, tile * BLOCK + block, q_stride, q_slot, Q, WRITE)
    else:
        _side(k, k_inverse, k_carrier, k_rms, k_gain, k_out, (tile - q_tiles) * BLOCK + block,
              k_stride, k_slot, K, WRITE)


class _Pair:
    def __init__(self, attention, rows):
        self.sides = (rows.query, rows.key)
        self.norms = (attention.q_norm, attention.k_norm)
        self.widths = tuple(side.module.out_features for side in self.sides)
        if self.widths != (5120, 1024) or not all(s.module.rank for s in self.sides):
            raise ValueError("Expected 32B asymmetric GQA with low-rank RMS carriers")
        self.calls = 0
        self.clear()

    def clear(self):
        self.inflight = None
        self.already_normalized = [None, None]

    def normalize(self, hidden):
        sides = self.sides
        projection = tuple(F.linear(hidden, side.module.weight[:-1] if side.module.diagonal else side.module.weight)
                           for side in sides)
        square = hidden.float().square() if any(s.diagonal is not None for s in sides) else None
        carrier = []
        for p, side in zip(projection, sides, strict=True):
            energy = p[..., side.active:].float().square().sum(-1)
            if side.diagonal is not None:
                energy = energy + square @ side.diagonal
            carrier.append(energy.sqrt().to(hidden.dtype))
        del square
        # Materialize the exact FP32 squares in original output order, then use
        # native contiguous FP32 RMS means and rsqrt for each independent width.
        shapes = tuple((*hidden.shape[:-1], w) for w in self.widths)
        squares = tuple(hidden.new_empty(shape, dtype=torch.float32) for shape in shapes)
        output = tuple(hidden.new_empty(shape) for shape in shapes)
        args = (*projection, *(s.inverse for s in sides), *carrier)
        tail = (*(p.shape[-1] for p in projection), *(s.module.energy_slot for s in sides))
        block = 512
        rows = hidden.shape[0] * hidden.shape[1]
        q_tiles = rows * self.widths[0] // block
        tiles = rows * sum(self.widths) // block
        gains = tuple(norm.weight for norm in self.norms)
        with torch.cuda.device(hidden.device):
            _restore_pair[(tiles,)](*args, *carrier, *gains, *squares, q_tiles, *tail,
                                    *self.widths, block, False, enable_fp_fusion=False)
            rms = tuple((x.mean(-1, keepdim=True) + norm.variance_epsilon).rsqrt()
                        for x, norm in zip(squares, self.norms, strict=True))
            _restore_pair[(tiles,)](*args, *rms, *gains, *output, q_tiles, *tail,
                                    *self.widths, block, True, enable_fp_fusion=False)
        return output

    def query(self, eager, hidden):
        self.clear()
        if not all(side.supports(hidden) for side in self.sides):
            return eager(hidden)
        self.calls += 1
        query, key = self.normalize(hidden)
        self.inflight = (hidden, key)
        self.already_normalized = [query, key]
        return query

    def key(self, eager, hidden):
        pending, self.inflight = self.inflight, None
        return pending[1] if pending is not None and pending[0] is hidden else eager(hidden)

    def norm(self, i, eager, hidden):
        previous = self.already_normalized[i]
        self.already_normalized[i] = None
        return hidden if hidden is previous else eager(hidden)


class CompactGQAPrefillNorm:
    """Opt in only for serialized prefill, inside the existing Q/K decode scope."""

    @torch.inference_mode()
    def __init__(self, model, runtime):
        if model.training or model.config.model_type != "olmo3":
            raise ValueError("Expected an evaluation OLMo 3 model")
        self.pairs = [_Pair(layer.self_attn, rows) for layer, rows in
                      zip(model.model.layers, runtime.rows.pairs, strict=True)]
        self.enabled = False

    @property
    def calls(self):
        return sum(pair.calls for pair in self.pairs)

    @contextmanager
    def active(self):
        if self.enabled:
            raise ValueError("The prefill scope cannot be nested")
        self.enabled = True
        try:
            with ExitStack() as stack:
                for pair in self.pairs:
                    q, k = (side.module for side in pair.sides)
                    stack.enter_context(patch.object(q, "forward", partial(pair.query, q.forward)))
                    stack.enter_context(patch.object(k, "forward", partial(pair.key, k.forward)))
                    for i, norm in enumerate(pair.norms):
                        stack.enter_context(patch.object(norm, "forward", partial(pair.norm, i, norm.forward)))
                yield
        finally:
            self.enabled = False
            for pair in self.pairs:
                pair.clear()
