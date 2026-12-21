"""Opt-in exact BF16 compact OLMo 3 execution for two shared request rows."""

from contextlib import nullcontext

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from .compact_decode_norm import CompactDecodeNormPairs
from .compact_decode_norm_batch import _BatchPair
from .compact_olmo3_prefill_norm import _paired_prefill_squares, _paired_prefill_write
from .olmo_decode import Decoder, decoder_layer_rope


@triton.jit(do_not_specialize=["qstride", "kstride", "qkeep", "kkeep"])
def _prepare_b2(hidden, q, k, qstride, kstride, qkeep, kkeep, hidden_square, rank_square,
                WIDTH: tl.constexpr, BLOCK: tl.constexpr, RANK: tl.constexpr):
    row, tile = tl.program_id(0), tl.program_id(1)
    i = row * WIDTH + tile * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(hidden + i).to(tl.float32)
    tl.store(hidden_square + i, x * x)
    if tile == 0:
        j = tl.arange(0, RANK)
        a = tl.load(q + row * qstride + qkeep + j).to(tl.float32)
        b = tl.load(k + row * kstride + kkeep + j).to(tl.float32)
        tl.store(rank_square + row * RANK + j, a * a)
        tl.store(rank_square + (2 + row) * RANK + j, b * b)


@triton.jit
def _energy_squares_side(thin, inverse, raw, energy, out, stride, slot, row, tile, column, index,
                         BLOCK: tl.constexpr):
    repair = tl.cast(tl.sqrt_rn(tl.load(raw + row)), tl.bfloat16, fp_downcast_rounding="rtne")
    if tile == slot // BLOCK:
        tl.store(energy + row, repair)
    source = tl.load(inverse + column)
    proj = tl.load(thin + row * stride + source, source >= 0, 0)
    value = tl.where(column == slot, repair, proj).to(tl.float32)
    tl.store(out + index, value * value)


@triton.jit(do_not_specialize=["qstride", "kstride", "qslot", "kslot"])
def _b2_energy_squares(q, k, qm, km, qraw, kraw, qe, ke, qs, ks, qstride, kstride, qslot, kslot,
                       WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(1)
    index = pid * BLOCK + tl.arange(0, BLOCK)
    row, tile = pid // (WIDTH // BLOCK), pid % (WIDTH // BLOCK)
    column = index % WIDTH
    if tl.program_id(0) == 0:
        _energy_squares_side(q, qm, qraw, qe, qs, qstride, qslot, row, tile, column, index, BLOCK)
    else:
        _energy_squares_side(k, km, kraw, ke, ks, kstride, kslot, row, tile, column, index, BLOCK)


class _Olmo3Pair(_BatchPair):
    def __init__(self, attention, *, short_rank, paired_prefill):
        super().__init__(attention, joint_reductions=False)
        self.short_rank = short_rank
        self.paired_prefill = paired_prefill
        if self.ranks != (8, 8):
            raise ValueError("Expected two eight-row RMS repair sketches")

    def short_terms(self, hidden, thin, strides):
        square = torch.empty_like(hidden, dtype=torch.float32)
        rank = hidden.new_empty((2, 2, 1, 8), dtype=torch.float32)
        _prepare_b2[(2, self.input_width // 512)](
            hidden, *thin, *strides, *self.active, square, rank, self.input_width, 512, 8,
            enable_fp_fusion=False,
        )
        return square, rank.sum(-1).unbind(0)

    def normalized(self, hidden):
        grouped = self.short_rank and hidden.shape[1] == 1
        if hidden.shape[1] == 1 and not grouped:
            return super().normalized(hidden)
        thin = tuple(F.linear(hidden, weight) for weight in self.weights)
        strides = tuple(value.shape[-1] for value in thin)
        if grouped:
            square, rank = self.short_terms(hidden, thin, strides)
        else:
            square = hidden.float().square()
            rank = tuple(x[..., n:].float().square().sum(-1)
                         for x, n in zip(thin, self.active, strict=True))
        raw = tuple(r + square @ d for r, d in zip(rank, self.diagonal, strict=True))
        rows = 2 * hidden.shape[1]
        grid = 2, rows * self.width // 512
        squares = tuple(torch.empty_like(hidden, dtype=torch.float32) for _ in self.modules)
        if grouped:
            energy = tuple(hidden.new_empty(hidden.shape[:2]) for _ in self.modules)
            _b2_energy_squares[grid](
                *thin, *self.inverse, *raw, *energy, *squares, *strides, *self.slots,
                self.width, 512, enable_fp_fusion=False,
            )
        else:
            energy = tuple(value.sqrt().to(hidden.dtype) for value in raw)
            _paired_prefill_squares[grid](
                *thin, *self.inverse, *energy, *squares, *strides, *self.slots,
                self.width, 512, enable_fp_fusion=False,
            )
        scales = tuple((square.mean(-1, keepdim=True) + eps).rsqrt()
                       for square, eps in zip(squares, self.eps, strict=True))
        out = tuple(torch.empty_like(hidden) for _ in self.modules)
        _paired_prefill_write[grid](
            *thin, *self.inverse, *energy, *scales, *self.gain, *out, *strides, *self.slots,
            self.width, 512, enable_fp_fusion=False,
        )
        return out

    def project_q(self, hidden):
        self.pending = self.normalized_q = self.normalized_k = None
        if (hidden.ndim != 3 or hidden.shape[0] != 2 or hidden.shape[2] != self.input_width
                or hidden.device != self.device or hidden.dtype != torch.bfloat16 or not hidden.is_contiguous()
                or (hidden.shape[1] != 1 and not self.paired_prefill)):
            return self.forwards[0](hidden)
        self.normalized_q, key = self.normalized(hidden)
        self.pending = (hidden, key)
        return self.normalized_q


class CompactOlmo3B2Pairs(CompactDecodeNormPairs):
    """Fixed batch size, preserving two independent BF16 trajectories."""

    @torch.inference_mode()
    def __init__(self, model, *, short_rank=True, paired_prefill=True):
        if model.training or model.device.type != "cuda" or model.config.model_type != "olmo3":
            raise ValueError("Expected an evaluation OLMo 3 CUDA model")
        self.pairs = [_Olmo3Pair(layer.self_attn, short_rank=short_rank, paired_prefill=paired_prefill)
                      for layer in model.model.layers]
        self.stream = torch.cuda.current_stream(model.device)
        self.running = False


class Olmo3B2Decoder(Decoder):
    """Capture the original layered Flash step at B2, retaining logits for audit."""

    @torch.inference_mode()
    def __init__(self, model, context, *, runtime=None, shared_cache=None):
        self.compact_runtime = runtime
        with decoder_layer_rope():
            super().__init__(model, batch=2, context=context, graph=False)
        if shared_cache is not None:
            if len(self.cache) != len(shared_cache) or any(
                (x.shape, x.device, x.dtype) != (y.shape, y.device, y.dtype)
                for x, y in zip(self.cache, shared_cache, strict=True)
            ):
                raise ValueError("Incompatible allocation for sequential shared KV")
            self.cache = shared_cache

        caller = torch.cuda.current_stream(self.device)
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(caller)
        with runtime.active() if runtime is not None else nullcontext():
            with torch.cuda.stream(stream):
                for _ in range(3):
                    self._step()
            caller.wait_stream(stream)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=stream):
                self.output = self._step()

    def _step(self):
        self.logits = self.forward(self.token, self.slots, self.position)
        return self.logits.argmax(-1)

    def replay(self, token, positions):
        self.token.copy_(token)
        self.position.copy_(positions)
        self.graph.replay()
