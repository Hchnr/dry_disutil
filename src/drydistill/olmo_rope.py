"""Restore OLMo 3's training-time RoPE policy on affected Transformers builds."""

from contextlib import contextmanager
from copy import deepcopy


def olmo_sliding_rotary_config(config):
    """Return a plain local-layer config for checkpoints loaded with one shared YaRN table."""
    if config.model_type != "olmo3":
        raise ValueError("Layer-specific OLMo RoPE requires an OLMo 3 model")
    parameters = config.rope_parameters
    if "sliding_attention" in parameters or parameters["rope_type"] == "default":
        return None
    if parameters["rope_type"] != "yarn":
        raise ValueError("Cannot infer the sliding-layer policy for this checkpoint")

    local_config = deepcopy(config)
    local_config.rope_parameters = {"rope_type": "default", "rope_theta": parameters["rope_theta"]}
    return local_config


@contextmanager
def olmo_layer_rope(model, enabled=True):
    local_config = olmo_sliding_rotary_config(model.config) if enabled else None
    if local_config is None:
        # Fixed upstream builds apply the checkpoint policy directly.
        yield model
        return

    from transformers.models.olmo3.modeling_olmo3 import Olmo3RotaryEmbedding

    rotary_modules = {}
    current = {}

    def start(_module, _args):
        current.clear()

    def local_position(_module, args, kwargs):
        hidden = kwargs["hidden_states"]
        device = hidden.device
        if device not in rotary_modules:
            rotary_modules[device] = Olmo3RotaryEmbedding(local_config, device=device)
        if device not in current:
            current[device] = rotary_modules[device](hidden, kwargs["position_ids"].to(device))
        kwargs["position_embeddings"] = current[device]
        return args, kwargs

    handles = [model.model.register_forward_pre_hook(start)]
    try:
        for layer in model.model.layers:
            if layer.self_attn.attention_type == "sliding_attention":
                handles.append(layer.self_attn.register_forward_pre_hook(local_position, with_kwargs=True))
        yield model
    finally:
        for handle in handles:
            handle.remove()
