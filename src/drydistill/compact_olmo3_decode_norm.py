"""Optional B1 Q/K restoration and RMS normalization for compact OLMo 3."""

import torch

from .compact_decode_norm import CompactDecodeNormPairs, _NormPair
from .olmo_decode import Decoder, decoder_layer_rope


class CompactOlmo3DecodeNormPairs(CompactDecodeNormPairs):
    """Reuse the exact PyTorch reductions with fused Q/K gather and writeback."""

    @torch.inference_mode()
    def __init__(self, model):
        if model.training or model.device.type != "cuda" or model.config.model_type != "olmo3":
            raise ValueError("Expected an evaluation OLMo 3 CUDA model")
        self.pairs = [_NormPair(layer.self_attn, one_kernel=False) for layer in model.model.layers]
        self.stream = torch.cuda.current_stream(model.device)
        self.running = False
        self.resident_extra_bytes = sum(
            tensor.numel() * tensor.element_size()
            for pair in self.pairs
            for tensor in (*pair.diagonal, *pair.inverse, *pair.gain)
        )


class CompactOlmo3Decoder(Decoder):
    """Capture a B1 decode step with optional compact normalization.

    With the runtime supplied, projections and norms are temporarily paired
    during CUDA graph capture. Prefill and other model forwards use the
    original implementations. The decoder keeps the runtime tensors alive.
    """

    @torch.inference_mode()
    def __init__(self, model, context, *, runtime=None):
        self.compact_runtime = runtime
        with decoder_layer_rope():
            if runtime is None:
                super().__init__(model, batch=1, context=context)
            else:
                if len(runtime.pairs) != len(model.model.layers) or any(
                    p.modules[0] is not layer.self_attn.q_proj
                    for p, layer in zip(runtime.pairs, model.model.layers, strict=True)
                ):
                    raise ValueError("The compact runtime belongs to another model")
                with runtime.active():
                    super().__init__(model, batch=1, context=context)

    def _step(self):
        self.logits = self.forward(self.token, self.slots, self.position)
        return self.logits.argmax(-1)

    def replay(self, token, position):
        """Replay the decode graph and retain its full-vocabulary logits."""
        self.token.copy_(token)
        self.position.copy_(position)
        self.graph.replay()
