"""Replay masked split graphs inside the native attention module and its hooks."""

from contextlib import ExitStack, contextmanager
from functools import partial
from unittest.mock import patch

import torch
from olmo32b_folded_masked_sdpa import ready
from olmo32b_shared_sliding_bias import SharedSlidingBias
from olmo32b_split_decoder_graph import POSITION, forward_attribute


class HookedSlidingSplit(SharedSlidingBias):
    """Leave the layer-specific RoPE pre-hook on the real attention call."""

    def __init__(self, model):
        super().__init__(model)
        self.block = None
        self.used_projection_graph = False

    def apply(self, attention, default, hidden_states, position_embeddings, attention_mask, past_key_values=None,
              **kwargs):
        block = self.block
        if (block is not None and block.attention is attention and position_embeddings is not None
                and all(block.matches(phase, POSITION) for phase in position_embeddings)):
            self.used_projection_graph = True
            query, key, value = block.before.run(hidden_states, *position_embeddings)
            context = self.attend(attention, query, key, value, past_key_values, attention_mask)
            return context, None
        return super().apply(attention, default, hidden_states, position_embeddings, attention_mask,
                             past_key_values, **kwargs)

    def apply_block(self, block, shape, default, hidden_states, attention_mask=None, position_ids=None,
                    past_key_values=None, use_cache=False, position_embeddings=None, **kwargs):
        attention = block.attention
        if (torch.is_grad_enabled() or not block.matches(hidden_states, shape) or attention.training
                or kwargs.get("output_attentions") or position_embeddings is None
                or not ready(hidden_states, attention_mask, past_key_values, attention.layer_idx)):
            return default(hidden_states, attention_mask, position_ids, past_key_values, use_cache,
                           position_embeddings, **kwargs)
        self.block = block
        self.used_projection_graph = False
        try:
            context, _ = attention(hidden_states=hidden_states, position_embeddings=position_embeddings,
                                   attention_mask=attention_mask, past_key_values=past_key_values,
                                   position_ids=position_ids, use_cache=use_cache, **kwargs)
        finally:
            self.block = None
        if not self.used_projection_graph:
            return block.after_projection(hidden_states, context)
        self.masked_graphs += 1
        return block.after.run(hidden_states, context.reshape(shape).contiguous())

    @contextmanager
    def active(self, split=None):
        with super().active(split), ExitStack() as hooks:
            if split is not None:
                for attention in self.attention:
                    attribute = forward_attribute(attention)
                    hooks.enter_context(patch.object(attention, attribute,
                                                     partial(self.apply, attention, getattr(attention, attribute))))
            yield
