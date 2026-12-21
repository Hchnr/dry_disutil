"""Open the packed 32B bundle with fixed, once-expanded Q/K gain buffers for inference."""

import torch
from transformers.models.olmo3.modeling_olmo3 import Olmo3RMSNorm

from olmo32b_exact_packed_qk_gain import PackedGainRMSNorm, SIDES, attrs, load_packed


@torch.inference_mode()
def cache_gains(model):
    """Replace the packed norms after final device placement, without changing the checkpoint."""
    norms = [(layer, side, attrs(layer, side)[1]) for layer in model.model.layers for side in SIDES]
    if model.training or any(not isinstance(norm, PackedGainRMSNorm) for _, _, norm in norms):
        raise ValueError("The cached gain view requires an evaluated packed Q/K checkpoint")
    for layer, side, norm in norms:
        original = Olmo3RMSNorm(0, eps=norm.variance_epsilon)
        del original.weight
        original.register_buffer("weight", norm.dense_weight(), persistent=False)
        setattr(layer.self_attn, f"{side}_norm", original.eval())
    return model


@torch.inference_mode()
def load_cached(folder, devices):
    """Load the strict packed bundle, then prepare a read-only inference view."""
    return cache_gains(load_packed(folder, devices))
