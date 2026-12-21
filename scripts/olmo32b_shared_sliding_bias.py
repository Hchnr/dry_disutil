"""Reuse one sliding-mask conversion across the native efficient attention calls."""

from contextlib import ExitStack, contextmanager
from functools import partial
from unittest.mock import patch

import torch
from olmo32b_folded_masked_sdpa import FoldedSlidingAttention, ready
from olmo32b_split_decoder_graph import POSITION, forward_attribute
from torch.nn import functional as F
from transformers.models.olmo3 import modeling_olmo3 as olmo


def prepare_bias(mask, kv_heads):
    """Keep the padded backing row aligned after expanding the KV groups."""
    length = mask.shape[-1]
    bias = torch.zeros(mask.shape, dtype=torch.bfloat16, device=mask.device).masked_fill_(~mask, -torch.inf)
    bias = F.pad(bias, (0, -length % 8))
    if bias.shape[0] > 1:
        bias = bias.repeat_interleave(kv_heads, dim=0)
    return bias[..., :length]


def efficient_masked_sdpa(query, key, value, bias, *, scale):
    batch, query_heads, queries, width = query.shape
    heads, tokens = key.shape[1:3]
    groups = query_heads // heads
    folded_q = query.reshape(batch * heads, groups, queries, width)
    folded_k = key.reshape(batch * heads, 1, tokens, width).expand(-1, groups, -1, -1)
    folded_v = value.reshape(batch * heads, 1, tokens, width).expand_as(folded_k)
    folded_bias = bias.expand(batch * heads, groups, queries, tokens)
    result, _, _, _ = torch.ops.aten._scaled_dot_product_efficient_attention(
        folded_q, folded_k, folded_v, folded_bias, False, 0.0, False, scale=scale,
    )
    return result.reshape(batch, query_heads, queries, width).transpose(1, 2).contiguous()


class SharedSlidingBias(FoldedSlidingAttention):
    """Use a per-forward mask and reuse the existing split block graphs."""

    def __init__(self, model):
        super().__init__(model)
        self.model = model
        self.prepared = {}
        self.conversions = 0
        self.masked_graphs = 0

    def forward(self, default, *args, **kwargs):
        self.prepared.clear()
        try:
            return default(*args, **kwargs)
        finally:
            self.prepared.clear()

    def attend(self, attention, query, key, value, cache, mask):
        # The native OLMo model supplies the same immutable mask to each sliding layer
        # within its own forward. Keep the object alive until that forward completes.
        saved = self.prepared.get(id(mask))
        if saved is None:
            saved = mask, prepare_bias(mask, key.shape[1])
            self.prepared[id(mask)] = saved
            self.conversions += 1
        key, value = cache.update(key, value, attention.layer_idx)
        result = efficient_masked_sdpa(query, key, value, saved[1], scale=attention.scaling)
        self.calls += 1
        return result

    def apply(self, attention, default, hidden_states, position_embeddings, attention_mask, past_key_values=None,
              **kwargs):
        if (torch.is_grad_enabled() or kwargs.get("output_attentions") or attention.training
                or position_embeddings is None or not ready(hidden_states, attention_mask, past_key_values,
                                                             attention.layer_idx)):
            return default(hidden_states, position_embeddings, attention_mask, past_key_values, **kwargs)
        shape = hidden_states.shape[:-1]
        head_shape = (*shape, -1, attention.head_dim)
        query = attention.q_norm(attention.q_proj(hidden_states)).view(head_shape).transpose(1, 2)
        key = attention.k_norm(attention.k_proj(hidden_states)).view(head_shape).transpose(1, 2)
        value = attention.v_proj(hidden_states).view(head_shape).transpose(1, 2)
        query, key = olmo.apply_rotary_pos_emb(query, key, *position_embeddings)
        context = self.attend(attention, query, key, value, past_key_values, attention_mask)
        return attention.o_proj(context.reshape(*shape, -1).contiguous()), None

    def apply_block(self, block, shape, default, hidden_states, attention_mask=None, position_ids=None,
                    past_key_values=None, use_cache=False, position_embeddings=None, **kwargs):
        attention = block.attention
        if (torch.is_grad_enabled() or not block.matches(hidden_states, shape) or attention.training
                or kwargs.get("output_attentions") or position_embeddings is None
                or not all(block.matches(position, POSITION) for position in position_embeddings)
                or not ready(hidden_states, attention_mask, past_key_values, attention.layer_idx)):
            return default(hidden_states, attention_mask, position_ids, past_key_values, use_cache,
                           position_embeddings, **kwargs)
        query, key, value = block.before.run(hidden_states, *position_embeddings)
        context = self.attend(attention, query, key, value, past_key_values, attention_mask)
        self.masked_graphs += 1
        return block.after.run(hidden_states, context.reshape(shape).contiguous())

    @contextmanager
    def active(self, split=None):
        if not self.serial.acquire(blocking=False):
            raise ValueError("The shared sliding bias uses one model forward at a time")
        try:
            with ExitStack() as scope:
                body = self.model.model
                attribute = forward_attribute(body)
                scope.enter_context(patch.object(body, attribute, partial(self.forward, getattr(body, attribute))))
                if split is None:
                    for attention in self.attention:
                        attribute = forward_attribute(attention)
                        scope.enter_context(patch.object(attention, attribute,
                                                        partial(self.apply, attention, getattr(attention, attribute))))
                else:
                    for block in split.blocks:
                        if block.attention not in self.attention:
                            continue
                        default = getattr(block.layer, block.layer_attribute)
                        shape = tuple(block.before.inputs[0].shape)
                        scope.enter_context(patch.object(block.layer, block.layer_attribute,
                                                        partial(self.apply_block, block, shape, default)))
                yield
        finally:
            self.prepared.clear()
            self.serial.release()
