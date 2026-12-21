"""Present masked GQA as independent batches without copying the KV heads."""

from contextlib import ExitStack, contextmanager
from functools import partial
from threading import Lock
from unittest.mock import patch

import torch
from olmo32b_fused_signed_key_cache import FusedLayer
from olmo32b_split_decoder_graph import forward_attribute
from torch.nn import functional as F
from transformers.cache_utils import DynamicCache, DynamicSlidingWindowLayer
from transformers.models.olmo3 import modeling_olmo3 as olmo


def folded_masked_sdpa(query, key, value, mask, *, scale):
    """Keep the stock masked SDPA call, with independent KV groups in the batch axis."""
    batch, query_heads, queries, width = query.shape
    kv_heads, tokens = key.shape[1:3]
    groups = query_heads // kv_heads
    folded_q = query.reshape(batch * kv_heads, groups, queries, width)
    folded_k = key.reshape(batch * kv_heads, 1, tokens, width).expand(-1, groups, -1, -1)
    folded_v = value.reshape(batch * kv_heads, 1, tokens, width).expand_as(folded_k)
    folded_mask = mask if mask.shape[0] == 1 else mask.repeat_interleave(kv_heads, dim=0)
    result = F.scaled_dot_product_attention(folded_q, folded_k, folded_v, attn_mask=folded_mask,
                                            dropout_p=0.0, is_causal=False, scale=scale)
    return result.reshape(batch, query_heads, queries, width).transpose(1, 2).contiguous()


def ready(hidden, mask, cache, index):
    if (mask is None or mask.dtype != torch.bool or mask.ndim != 4 or hidden.ndim != 3 or hidden.shape[1] != 1
            or hidden.dtype != torch.bfloat16 or mask.shape[0] not in (1, hidden.shape[0])
            or mask.shape[1:3] != (1, 1) or mask.device != hidden.device or type(cache) is not DynamicCache):
        return False
    layer = cache.layers[index]
    if type(layer) is not DynamicSlidingWindowLayer or not layer.is_initialized:
        return False
    updater = layer.update
    if isinstance(updater, FusedLayer) and (
        not updater.enabled or not hasattr(updater, "packed") or updater.slot >= updater.capacity
        or layer.keys is not updater.published_keys or layer.values is not updater.published_values
        or updater.packed.shape[0] != hidden.shape[0] or updater.packed.device != hidden.device
    ):
        return False
    length, _ = layer.get_mask_sizes(1)
    return length == mask.shape[-1]


class FoldedSlidingAttention:
    """Opt into exact masked decode for the pinned BF16 OLMo 32B SDPA layers."""

    def __init__(self, model):
        config = model.config
        if (model.training or config.model_type != "olmo3" or config._attn_implementation != "sdpa"
                or config.num_attention_heads != 40 or config.num_key_value_heads != 8):
            raise ValueError("Expected an evaluated OLMo 32B SDPA model")
        self.attention = [layer.self_attn for layer in model.model.layers
                          if layer.self_attn.attention_type == "sliding_attention"]
        if any(type(a) is not olmo.Olmo3Attention or a.head_dim != 128 or a.q_proj.weight.device.type != "cuda"
               or torch.cuda.get_device_capability(a.q_proj.weight.device) != (9, 0) for a in self.attention):
            raise ValueError("The verified layout requires native OLMo attention on H100")
        self.serial = Lock()
        self.calls = 0

    def apply(self, attention, default, hidden_states, position_embeddings, attention_mask, past_key_values=None,
              **kwargs):
        i = attention.layer_idx
        if (torch.is_grad_enabled() or kwargs.get("output_attentions") or attention.training
                or position_embeddings is None or not ready(hidden_states, attention_mask, past_key_values, i)):
            return default(hidden_states, position_embeddings, attention_mask, past_key_values, **kwargs)
        input_shape = hidden_states.shape[:-1]
        head_shape = (*input_shape, -1, attention.head_dim)
        query = attention.q_norm(attention.q_proj(hidden_states)).view(head_shape).transpose(1, 2)
        key = attention.k_norm(attention.k_proj(hidden_states)).view(head_shape).transpose(1, 2)
        value = attention.v_proj(hidden_states).view(head_shape).transpose(1, 2)
        query, key = olmo.apply_rotary_pos_emb(query, key, *position_embeddings)
        key, value = past_key_values.update(key, value, i)
        context = folded_masked_sdpa(query, key, value, attention_mask, scale=attention.scaling)
        self.calls += 1
        return attention.o_proj(context.reshape(*input_shape, -1).contiguous()), None

    @contextmanager
    def active(self):
        if not self.serial.acquire(blocking=False):
            raise ValueError("The folded attention scope uses a single inference stream at a time")
        try:
            with ExitStack() as scope:
                for attention in self.attention:
                    attribute = forward_attribute(attention)
                    scope.enter_context(patch.object(attention, attribute,
                                                    partial(self.apply, attention, getattr(attention, attribute))))
                yield
        finally:
            self.serial.release()
