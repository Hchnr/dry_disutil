"""Capture exact OLMo 32B decode arithmetic around the native dynamic attention boundary."""

from contextlib import ExitStack, contextmanager
from unittest.mock import patch

import torch
from transformers.cache_utils import DynamicCache
from transformers.models.olmo3 import modeling_olmo3 as olmo

from bench_olmo32b_static_gather_decode import Restore


HIDDEN = (2, 1, 5120)
POSITION = (1, 1, 128)


class Graph:
    def __init__(self, compute, shapes, weight, stream):
        self.graph = torch.cuda.CUDAGraph()
        self.calls = 0
        with torch.cuda.stream(stream):
            self.inputs = [weight.new_zeros(shape) for shape in shapes]
            compute(*self.inputs)
        with torch.cuda.graph(self.graph, stream=stream):
            self.output = compute(*self.inputs)

    def run(self, *actual):
        for held, fresh in zip(self.inputs, actual, strict=True):
            held.copy_(fresh)
        self.graph.replay()
        self.calls += 1
        return self.output


def forward_attribute(module):
    return "_old_forward" if hasattr(module, "_hf_hook") and hasattr(module, "_old_forward") else "forward"


class Block:
    def __init__(self, layer, stream):
        self.layer = layer
        self.attention = layer.self_attn
        attn = self.attention
        self.layer_attribute, self.attention_attribute = map(forward_attribute, (layer, attn))
        self.native_layer = getattr(layer, self.layer_attribute)
        self.native_attention = getattr(attn, self.attention_attribute)
        self.q, self.k = Restore(attn.q_proj), Restore(attn.k_proj)
        weight = attn.q_proj.weight
        self.device, self.dtype = weight.device, weight.dtype
        if (type(layer) is not olmo.Olmo3DecoderLayer or attn.config._attn_implementation != "sdpa" or
                attn.head_dim != 128 or weight.dtype != torch.bfloat16 or
                any(p.device != self.device or p.dtype != self.dtype for p in layer.parameters())):
            raise ValueError("The fixed decode graph requires a local BF16 OLMo 32B SDPA decoder layer")
        self.before = Graph(self.before_attention, (HIDDEN, POSITION, POSITION), weight, stream)
        self.after = Graph(self.after_attention, (HIDDEN, HIDDEN), weight, stream)
        self.requesting = False
        self.used_before = False

    def before_attention(self, hidden, cos, sin):
        attention = self.attention
        shape = (*hidden.shape[:-1], -1, attention.head_dim)
        query = attention.q_norm(self.q.forward(hidden)).view(shape).transpose(1, 2)
        key = attention.k_norm(self.k.forward(hidden)).view(shape).transpose(1, 2)
        value = attention.v_proj(hidden).view(shape).transpose(1, 2)
        query, key = olmo.apply_rotary_pos_emb(query, key, cos, sin)
        return query, key, value

    def after_projection(self, residual, projected):
        layer = self.layer
        hidden = residual + layer.post_attention_layernorm(projected)
        return hidden + layer.post_feedforward_layernorm(layer.mlp(hidden))

    def after_attention(self, residual, context):
        return self.after_projection(residual, self.attention.o_proj(context))

    def matches(self, tensor, shape):
        return (tensor is not None and tuple(tensor.shape) == shape and tensor.dtype == self.dtype
                and tensor.device == self.device and tensor.is_contiguous())

    def attention_forward(self, hidden_states, position_embeddings, attention_mask, past_key_values=None, **kwargs):
        if not (self.requesting and position_embeddings is not None and
                all(self.matches(position, POSITION) for position in position_embeddings)):
            return self.native_attention(hidden_states, position_embeddings, attention_mask, past_key_values, **kwargs)
        self.used_before = True
        query, key, value = self.before.run(hidden_states, *position_embeddings)
        attn = self.attention
        key, value = past_key_values.update(key, value, attn.layer_idx)
        interface = olmo.ALL_ATTENTION_FUNCTIONS.get_interface(attn.config._attn_implementation,
                                                               olmo.eager_attention_forward)
        return interface(attn, query, key, value, attention_mask, dropout=0.0, scaling=attn.scaling,
                         sliding_window=attn.sliding_window, **kwargs)

    def layer_forward(self, hidden_states, attention_mask=None, position_ids=None, past_key_values=None,
                      use_cache=False, position_embeddings=None, **kwargs):
        if (not self.matches(hidden_states, HIDDEN) or self.layer.training or attention_mask is not None or
                kwargs.get("output_attentions") or type(past_key_values) is not DynamicCache or
                not past_key_values.layers[self.attention.layer_idx].is_initialized):
            return self.native_layer(hidden_states, attention_mask=attention_mask, position_ids=position_ids,
                                     past_key_values=past_key_values, use_cache=use_cache,
                                     position_embeddings=position_embeddings, **kwargs)
        self.requesting = True
        self.used_before = False
        try:
            context, _ = self.attention(hidden_states=hidden_states, attention_mask=attention_mask,
                                        position_ids=position_ids, past_key_values=past_key_values, use_cache=use_cache,
                                        position_embeddings=position_embeddings, **kwargs)
        finally:
            self.requesting = False
        if not self.used_before:
            return self.after_projection(hidden_states, context)
        return self.after.run(hidden_states, context.reshape(HIDDEN).contiguous())


class SplitDecoderGraphs:
    """Evaluation-only graph scope on the original caller streams and loaded weights."""

    @torch.inference_mode()
    def __init__(self, model):
        if model.training or len(model.model.layers) != 64:
            raise ValueError("Expected an evaluation OLMo 32B network")
        devices = {layer.self_attn.q_proj.weight.device for layer in model.model.layers}
        if any(d.type != "cuda" or torch.cuda.get_device_capability(d) != (9, 0) for d in devices):
            raise ValueError("The measured runtime is scoped to H100 SM90")
        self.callers = {d: torch.cuda.current_stream(d) for d in devices}
        streams = {d: torch.cuda.Stream(d) for d in devices}
        for d, stream in streams.items():
            stream.wait_stream(self.callers[d])
        self.blocks = []
        for layer in model.model.layers:
            d = layer.self_attn.q_proj.weight.device
            with torch.cuda.device(d):
                self.blocks.append(Block(layer, streams[d]))
        for d, caller in self.callers.items():
            caller.wait_stream(streams[d])
        self.active_run = False

    @property
    def calls(self):
        return sum(b.before.calls for b in self.blocks), sum(b.after.calls for b in self.blocks)

    @contextmanager
    def active(self):
        if self.active_run or any(torch.cuda.current_stream(d) != s for d, s in self.callers.items()):
            raise ValueError("The split decoder graphs require their original serialized CUDA streams")
        self.active_run = True
        try:
            with ExitStack() as stack:
                for block in self.blocks:
                    stack.enter_context(patch.object(block.layer, block.layer_attribute, block.layer_forward))
                    stack.enter_context(patch.object(block.attention, block.attention_attribute, block.attention_forward))
                yield
        finally:
            self.active_run = False
