"""Apply the same prefill normalization/rotation boundary to a dense control."""

import torch

from .compact_decode_norm import _NormPair
from .olmo3_slot_prefill_rotary import HEAD_DIM, WIDTH, CompactOlmo3SlotPrefillRotary, _slot_rotary


class _DensePair:
    project_k = _NormPair.project_k
    norm_q = _NormPair.norm_q
    norm_k = _NormPair.norm_k

    @torch.inference_mode()
    def __init__(self, attention):
        self.modules = attention.q_proj, attention.k_proj
        self.norms = attention.q_norm, attention.k_norm
        if attention.head_dim != HEAD_DIM or any(t.weight.shape != (WIDTH, WIDTH) for t in self.modules):
            raise ValueError("Expected full-width BF16 OLMo 3 attention")
        self.forwards = tuple(t.forward for t in self.modules)
        self.norm_forwards = tuple(t.forward for t in self.norms)
        self.gain = tuple(t.weight.float() for t in self.norms)
        self.eps = tuple(t.variance_epsilon for t in self.norms)
        self.identity = torch.arange(WIDTH, device=self.modules[0].weight.device, dtype=torch.int32)
        self.position = self.rotated = self.pending = self.normalized_q = self.normalized_k = None
        self.calls = 0

    def project_q(self, hidden):
        self.pending = self.normalized_q = self.normalized_k = None
        if self.position is None:
            return self.forwards[0](hidden)
        cos, sin = self.position
        dense = tuple(project(hidden) for project in self.forwards)
        mean = tuple(t.float().pow(2).mean(-1, keepdim=True) for t in dense)
        out = tuple(torch.empty_like(t) for t in dense)
        planes = 256
        # The identity maps retain all dense channels. Slot -1 disables the
        # otherwise shared kernel's auxiliary energy load at every coordinate.
        _slot_rotary[(2, hidden.shape[1] * WIDTH // (2 * planes))](
            *dense, self.identity, self.identity, *dense, *mean, *self.gain, *out, cos, sin,
            WIDTH, WIDTH, -1, -1, cos.stride(1), sin.stride(1), *self.eps, planes, enable_fp_fusion=False,
        )
        self.rotated = out
        self.normalized_q = out[0]
        self.pending = hidden, out[1]
        self.calls += 1
        return out[0]


class DenseOlmo3SlotPrefillRotary(CompactOlmo3SlotPrefillRotary):
    """Fuse the dense RMS write and native BF16 RoPE after exact FP32 means."""

    @torch.inference_mode()
    def __init__(self, model):
        if model.training or model.device.type != "cuda" or model.config.model_type != "olmo3":
            raise ValueError("Expected an evaluation OLMo 3 CUDA model")
        self.attentions = [block.self_attn for block in model.model.layers]
        self.pairs = [_DensePair(attention) for attention in self.attentions]
        self.stream = torch.cuda.current_stream(model.device)
        self.running = False
        self.resident_extra_bytes = sum(
            t.numel() * t.element_size() for pair in self.pairs for t in (*pair.gain, pair.identity)
        )
