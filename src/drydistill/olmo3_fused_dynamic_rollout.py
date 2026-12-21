"""Capture native-mask OLMo 3 decoding with the exact paired short-rank Q/K runtime."""

from .compact_olmo3_short_rank import CompactOlmo3ShortRankPairs
from .olmo3_dynamic_rollout import CapturedOlmo3DynamicDecode


class CapturedOlmo3FusedDynamicDecode(CapturedOlmo3DynamicDecode):
    """Retain the paired parameters and native-sized cache behind a whole decode graph."""

    def __init__(self, model, prefix, num_steps, paired):
        if not isinstance(paired, CompactOlmo3ShortRankPairs) or len(paired.pairs) != len(model.model.layers):
            raise ValueError("Expected the fixed B1 short-rank Q/K runtime")
        for pair, layer in zip(paired.pairs, model.model.layers, strict=True):
            if pair.modules != (layer.self_attn.q_proj, layer.self_attn.k_proj):
                raise ValueError("The paired projections must belong to the captured model")
        self.paired = paired
        with paired.active():
            super().__init__(model, prefix, num_steps)
