"""Opt-in OLMo decoding over a compact key cache without unpacking its history."""

from contextlib import contextmanager
from functools import partial

import torch
from torch.nn import functional as F
from transformers.models.olmo3.modeling_olmo3 import apply_rotary_pos_emb

from .compact_cache import CompactDynamicCache
from .query_compact import CompactProjection


def key_layout(indices, heads, width):
    owners = indices // width
    counts = torch.bincount(owners, minlength=heads)
    offsets = torch.cat((counts.new_zeros(1), counts.cumsum(0)))
    coordinates = torch.zeros((heads, width), dtype=torch.int32, device=indices.device)
    slots = torch.arange(indices.numel(), device=indices.device) - offsets[owners]
    coordinates[owners, slots] = (indices % width).int()
    return offsets.int(), coordinates


class PackedDecodeCache(CompactDynamicCache):
    """An ordinary packed prefill cache that also exposes per-head decode ranges."""

    def __init__(self, model, minimum_context=128, fuse_norm=False):
        super().__init__(model)
        self.minimum_context = minimum_context
        self.layouts = [
            key_layout(keep, *self.channels) if keep is not None and values is None else None
            for keep, values in zip(self.key_indices, self.value_indices, strict=True)
        ]
        self.native_calls = 0
        self.dense_key_reads = 0
        self.projection_indices = [
            (
                inverse_projection(block.self_attn.q_proj), inverse_projection(block.self_attn.k_proj)
            ) if fuse_norm and layout is not None else (None, None)
            for layout, block in zip(self.layouts, model.model.layers, strict=True)
        ]

    def update(self, key_states, value_states, layer_idx, *args, **kwargs):
        self.dense_key_reads += int(self.key_indices[layer_idx] is not None)
        return super().update(key_states, value_states, layer_idx, *args, **kwargs)

    def supports(self, layer, hidden, mask):
        if (
            self.layouts[layer] is None
            or not hidden.is_cuda
            or hidden.shape[1] != 1
            or self.get_seq_length(layer) < self.minimum_context
        ):
            return False
        if mask is None:
            return True
        length, _ = self.get_mask_sizes(1, layer)
        return mask.ndim == 4 and mask.shape[0] in (1, hidden.shape[0]) and mask.shape[1:] == (1, 1, length)


def inverse_projection(projection):
    if not isinstance(projection, CompactProjection):
        return None
    keep = projection.keep
    inverse = torch.full((projection.out_features,), -1, dtype=torch.int32, device=keep.device)
    inverse[keep] = torch.arange(keep.numel(), dtype=torch.int32, device=keep.device)
    return inverse


def normalized_projection(hidden, projection, norm, inverse):
    if inverse is None:
        return norm(projection(hidden))

    from .packed_attention_kernels import compact_rms

    weight = projection.weight
    thin = F.linear(hidden, weight[:-1] if projection.diagonal else weight)
    energy = hidden.float().square() @ weight[-1].float().square() if projection.diagonal else None
    return compact_rms(thin, norm.weight, inverse, projection.keep.numel(), norm.variance_epsilon, energy)


def _decode(layer, fallback, hidden_states, position_embeddings, attention_mask, past_key_values=None, **kwargs):
    idx = layer.layer_idx
    if (
        layer.training
        or torch.is_grad_enabled()
        or kwargs.get("output_attentions")
        or not isinstance(past_key_values, PackedDecodeCache)
        or not past_key_values.supports(idx, hidden_states, attention_mask)
    ):
        return fallback(hidden_states, position_embeddings, attention_mask, past_key_values, **kwargs)

    from .packed_attention_kernels import packed_decode

    input_shape = hidden_states.shape[:-1]
    shape = (*input_shape, -1, layer.head_dim)
    query_idx, key_idx = past_key_values.projection_indices[idx]
    query = normalized_projection(hidden_states, layer.q_proj, layer.q_norm, query_idx).view(shape).transpose(1, 2)
    key = normalized_projection(hidden_states, layer.k_proj, layer.k_norm, key_idx).view(shape).transpose(1, 2)
    value = layer.v_proj(hidden_states).view(shape).transpose(1, 2)
    query, key = apply_rotary_pos_emb(query, key, *position_embeddings)
    keys, values = past_key_values.update_packed(key, value, idx)
    layout = past_key_values.layouts[idx]
    result = packed_decode(query, keys, values, *layout, layer.scaling, attention_mask)
    past_key_values.native_calls += 1
    return layer.o_proj(result.reshape(*input_shape, -1)), None


@contextmanager
def packed_decoding(model):
    """Route supported OLMo attention calls to the packed CUDA decoder."""
    if model.config.model_type != "olmo3":
        raise ValueError("Packed decoding currently targets OLMo 3")
    forwards = [(block.self_attn, block.self_attn.forward) for block in model.model.layers]
    try:
        for layer, forward in forwards:
            layer.forward = partial(_decode, layer, forward)
        yield model
    finally:
        for layer, forward in forwards:
            layer.forward = forward
