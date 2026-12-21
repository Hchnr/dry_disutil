"""Restore and rotate compact Q/K for variable B1 slot prefills."""

from contextlib import ExitStack, contextmanager
from unittest.mock import patch

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from transformers.models.olmo3 import modeling_olmo3

from .compact_olmo3_prefill_norm import CompactOlmo3PrefillNormPairs, _PrefillNormPair
from .olmo3_b2_prefill_rotary_signed_zero import _signed_side
from .olmo3_b2_prefill_short_terms import _square_prefill_inputs
from .olmo3_b2_rms_scalar_write import _energy_and_squares

WIDTH, HEAD_DIM, RANK = 4096, 128, 8


@triton.jit(do_not_specialize=["qstride", "kstride", "qslot", "kslot"])
def _slot_rotary(q, k, qm, km, qe, ke, qmean, kmean, qg, kg, qo, ko, cos, sin,
                 qstride, kstride, qslot, kslot, COS_T: tl.constexpr, SIN_T: tl.constexpr,
                 QEPS: tl.constexpr, KEPS: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(1) // (2048 // BLOCK)
    plane = (tl.program_id(1) % (2048 // BLOCK)) * BLOCK + tl.arange(0, BLOCK)
    low = (plane // 64) * 128 + plane % 64
    high = low + 64
    c = cos + row * COS_T
    s = sin + row * SIN_T
    if tl.program_id(0) == 0:
        _signed_side(q, qm, qe, qmean, qg, qo, c, s, qstride, qslot, row, low, high, plane % 64, QEPS)
    else:
        _signed_side(k, km, ke, kmean, kg, ko, c, s, kstride, kslot, row, low, high, plane % 64, KEPS)


class _SlotPair(_PrefillNormPair):
    def __init__(self, attention):
        super().__init__(attention, one_kernel=False)
        if attention.head_dim != HEAD_DIM or self.ranks != (RANK, RANK):
            raise ValueError("Expected 128-wide heads and eight low-rank carrier terms")
        self.position = self.rotated = None
        self.calls = 0

    def project_q(self, hidden):
        if self.position is None:
            self.pending = self.normalized_q = self.normalized_k = None
            return self.forwards[0](hidden)
        return super().project_q(hidden)

    def normalized(self, hidden):
        if self.position is None:
            return super().normalized(hidden)

        cos, sin = self.position
        thin = tuple(F.linear(hidden, weight) for weight in self.weights)
        strides = tuple(t.shape[-1] for t in thin)
        rows, block = hidden.shape[1], 512
        hidden_square = torch.empty_like(hidden, dtype=torch.float32)
        short = tuple(hidden.new_empty((1, rows, RANK), dtype=torch.float32) for _ in thin)
        _square_prefill_inputs[(rows, WIDTH // block)](
            hidden, *thin, *strides, *self.active, hidden_square, *short, WIDTH, block, RANK,
            enable_fp_fusion=False,
        )
        rank = tuple(value.sum(-1) for value in short)
        diagonal = tuple(hidden_square @ value for value in self.diagonal)
        energy = tuple(hidden.new_empty((1, rows)) for _ in thin)
        squares = tuple(torch.empty_like(hidden, dtype=torch.float32) for _ in thin)
        _energy_and_squares[(2, rows * WIDTH // block)](
            *thin, *self.inverse, *rank, *diagonal, *energy, *squares, *strides, *self.slots,
            WIDTH, block, enable_fp_fusion=False,
        )
        # Leave the native FP32 row reduction order intact at every prompt length.
        mean = tuple(value.mean(-1, keepdim=True) for value in squares)
        output = tuple(torch.empty_like(hidden) for _ in thin)
        planes = 256
        _slot_rotary[(2, rows * WIDTH // (2 * planes))](
            *thin, *self.inverse, *energy, *mean, *self.gain, *output, cos, sin,
            *strides, *self.slots, cos.stride(1), sin.stride(1), *self.eps, planes, enable_fp_fusion=False,
        )
        self.rotated = output
        self.calls += 1
        return output


class CompactOlmo3SlotPrefillRotary(CompactOlmo3PrefillNormPairs):
    """Run the exact fused epilogue in a serialized slot-prefill scope."""

    @torch.inference_mode()
    def __init__(self, model):
        if model.training or model.device.type != "cuda" or model.config.model_type != "olmo3":
            raise ValueError("Expected an evaluation OLMo 3 CUDA model")
        self.attentions = [block.self_attn for block in model.model.layers]
        self.pairs = [_SlotPair(attention) for attention in self.attentions]
        self.stream = torch.cuda.current_stream(model.device)
        self.running = False
        self.resident_extra_bytes = sum(
            t.numel() * t.element_size() for pair in self.pairs for t in (*pair.diagonal, *pair.inverse, *pair.gain)
        )

    @property
    def calls(self):
        return sum(pair.calls for pair in self.pairs)

    @contextmanager
    def active(self):
        pending = None
        original = modeling_olmo3.apply_rotary_pos_emb

        def setup(pair):
            def prepare(_attention, args, kwargs):
                nonlocal pending
                hidden = args[0] if args else kwargs["hidden_states"]
                cos, sin = args[1] if len(args) > 1 else kwargs["position_embeddings"]
                if (hidden.ndim != 3 or hidden.shape[0] != 1 or hidden.shape[1] < 2
                        or hidden.shape[-1] != WIDTH or hidden.dtype != torch.bfloat16
                        or not hidden.is_contiguous()
                        or any(t.shape != (*hidden.shape[:2], HEAD_DIM) or t.stride(-1) != 1
                               or t.dtype != hidden.dtype or t.device != hidden.device for t in (cos, sin))):
                    return
                if pending is not None:
                    raise ValueError("An earlier prefill has not consumed its rotated projections")
                pair.position = cos, sin
                pending = pair
            return prepare

        def rotate(q, k, cos, sin, unsqueeze_dim=1):
            nonlocal pending
            if pending is None:
                return original(q, k, cos, sin, unsqueeze_dim)
            pair, pending = pending, None
            if (pair.rotated is None or unsqueeze_dim != 1 or cos is not pair.position[0]
                    or sin is not pair.position[1]
                    or (q.data_ptr(), k.data_ptr()) != tuple(t.data_ptr() for t in pair.rotated)):
                raise ValueError("Native attention did not consume the paired rotated projections")
            pair.position = pair.rotated = None
            return q, k

        with super().active(), ExitStack() as scope:
            scope.enter_context(patch.object(modeling_olmo3, "apply_rotary_pos_emb", rotate))
            for attention, pair in zip(self.attentions, self.pairs, strict=True):
                scope.callback(attention.register_forward_pre_hook(setup(pair), with_kwargs=True).remove)
            try:
                yield
                if pending is not None:
                    raise ValueError("A native prefill rotation was not consumed")
            finally:
                for pair in self.pairs:
                    pair.position = pair.rotated = None
