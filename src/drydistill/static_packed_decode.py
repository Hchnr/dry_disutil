"""OLMo decoding with fixed-capacity key storage and a sliding ring."""

from copy import deepcopy
from dataclasses import dataclass

import torch
from transformers.models.olmo3.modeling_olmo3 import Olmo3RotaryEmbedding, apply_rotary_pos_emb

from .compact_cache import key_cache_indices
from .packed_attention_kernels import packed_decode, store_static_step
from .packed_decode import inverse_projection, key_layout, normalized_projection


@dataclass
class StaticLayer:
    keys: torch.Tensor
    values: torch.Tensor
    keep: torch.Tensor
    layout: tuple[torch.Tensor, torch.Tensor]
    query_inverse: torch.Tensor | None
    key_inverse: torch.Tensor | None
    frequencies: tuple[torch.Tensor, torch.Tensor]

    @property
    def capacity(self):
        return self.keys.shape[1]

    def seed(self, keys, values, length):
        # The sliding attention cache may contain only the tail of the prefix.
        tail = min(keys.shape[2], self.capacity)
        if tail == 0:
            return
        start = length - tail
        positions = torch.arange(start, length, device=keys.device) % self.capacity
        key_rows = keys[:, :, -tail:].transpose(1, 2).flatten(-2).index_select(-1, self.keep)
        self.keys.index_copy_(1, positions, key_rows)
        self.values.index_copy_(1, positions, values[:, :, -tail:].transpose(1, 2))


def rotary_tables(model, tokens, capacity):
    """Compute the official sliding/global tables for the same decode positions."""
    config = model.config
    core = model.model
    pos = torch.arange(capacity, device=tokens.device)[None]
    embed = core.embed_tokens(tokens)
    if "sliding_attention" in config.rope_parameters:
        return {
            name: core.rotary_emb(embed, pos, layer_type=name)
            for name in ("full_attention", "sliding_attention")
        }
    shared = core.rotary_emb(embed, pos)
    params = config.rope_parameters
    if params["rope_type"] == "default":
        return {"full_attention": shared, "sliding_attention": shared}
    if params["rope_type"] != "yarn":
        raise ValueError("Expected plain RoPE or the OLMo 3 YaRN checkpoint")
    local = deepcopy(config)
    local.rope_parameters = {"rope_type": "default", "rope_theta": params["rope_theta"]}
    sliding = Olmo3RotaryEmbedding(local, device=tokens.device)(embed, pos)
    return {"full_attention": shared, "sliding_attention": sliding}


class StaticDecoder:
    """Single-token decoding with rotating slots and optional ragged keys."""

    @torch.inference_mode()
    def __init__(self, model, batch, capacity, *, packed=True, graph=True, fuse_norm=True):
        cfg = model.config
        if (
            cfg.model_type != "olmo3"
            or model.training
            or getattr(cfg, "compact_value", None) is not None
            or not 8 <= capacity <= cfg.max_position_embeddings
            or batch < 1
        ):
            raise ValueError("Expected evaluation-mode OLMo 3 with ordinary values and a valid cache size")
        self.model = model
        self.device = model.get_input_embeddings().weight.device
        if self.device.type != "cuda" or any(t.device != self.device for t in model.parameters()):
            raise ValueError("Static decoding requires one CUDA device")
        self.batch = batch
        self.capacity = capacity
        self.packed = packed
        if not packed:
            from flash_attn import flash_attn_with_kvcache

            self.attend = flash_attn_with_kvcache
        self.token = torch.zeros((batch, 1), device=self.device, dtype=torch.long)
        self.position = torch.zeros(batch, device=self.device, dtype=torch.int32)
        self.length = None
        self.graph = None
        tables = rotary_tables(model, self.token[:1], capacity)
        self.states = []
        heads = cfg.num_key_value_heads
        for block in model.model.layers:
            attn = block.self_attn
            width = attn.head_dim
            layer_cap = min(capacity, attn.sliding_window or capacity)
            gain = attn.k_norm.weight.detach().view(heads, width)
            if packed:
                keep = key_cache_indices(gain == 0)
            else:
                keep = torch.arange(heads * width, device=self.device)
            if not keep.numel():
                raise ValueError("An empty key projection needs a dedicated cache path")
            shape = (batch, layer_cap)
            self.states.append(
                StaticLayer(
                    keys=torch.empty((*shape, keep.numel()), dtype=model.dtype, device=self.device),
                    values=torch.empty((*shape, heads, width), dtype=model.dtype, device=self.device),
                    keep=keep,
                    layout=key_layout(keep, heads, width) if packed else (None, None),
                    query_inverse=inverse_projection(attn.q_proj) if fuse_norm else None,
                    key_inverse=inverse_projection(attn.k_proj) if fuse_norm else None,
                    frequencies=tables[attn.attention_type],
                )
            )
        if graph:
            self._capture()

    def _capture(self):
        stream = torch.cuda.Stream(device=self.device)
        caller = torch.cuda.current_stream(self.device)
        stream.wait_stream(caller)
        with torch.cuda.stream(stream):
            for _ in range(3):
                self._advance()
        caller.wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream):
            self.output = self._advance()

    def _advance(self):
        x = self.model.model.embed_tokens(self.token)
        for block, state in zip(self.model.model.layers, self.states, strict=True):
            attn = block.self_attn
            shape = (self.batch, 1, -1, attn.head_dim)
            q = normalized_projection(x, attn.q_proj, attn.q_norm, state.query_inverse).view(shape)
            k = normalized_projection(x, attn.k_proj, attn.k_norm, state.key_inverse).view(shape)
            v = attn.v_proj(x).view(shape)
            cos, sin = (table[0].index_select(0, self.position)[:, None, :] for table in state.frequencies)
            q, k = apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=2)
            store_static_step(k, v, state.keys, state.values, state.keep, self.position)
            lengths = (self.position + 1).clamp_max(state.capacity)
            if self.packed:
                out = packed_decode(
                    q.transpose(1, 2), state.keys[:, None], state.values.transpose(1, 2),
                    *state.layout, attn.scaling, lengths=lengths,
                )
            else:
                dense = state.keys.view_as(state.values)
                out = self.attend(q, dense, state.values, cache_seqlens=lengths, softmax_scale=attn.scaling)
            x = x + block.post_attention_layernorm(attn.o_proj(out.reshape(self.batch, 1, -1)))
            x = x + block.post_feedforward_layernorm(block.mlp(x))
        self.position.add_(1)
        return self.model.lm_head(self.model.model.norm(x))

    @torch.inference_mode()
    def seed(self, dense_cache, length):
        if not 0 < length < self.capacity or len(dense_cache.layers) != len(self.states):
            raise ValueError("Prefix cannot be seeded into the fixed cache")
        for state, layer in zip(self.states, dense_cache.layers, strict=True):
            expected = min(length, layer.sliding_window - 1) if layer.is_sliding else length
            if layer.keys.shape[0] != self.batch or layer.keys.shape[2] != expected:
                raise ValueError("Incomplete prefill cache")
            state.seed(layer.keys, layer.values, length)
        self.position.fill_(length)
        self.length = length

    @torch.inference_mode()
    def step(self, tokens):
        if self.length is None or self.length >= self.capacity or tokens.shape != self.token.shape:
            raise ValueError("Seed the cache before decoding and keep positions within the reserved context")
        self.token.copy_(tokens)
        self.length += 1
        if self.graph is None:
            return self._advance()
        self.graph.replay()
        return self.output

    def cache_bytes(self):
        return sum(t.numel() * t.element_size() for state in self.states for t in (state.keys, state.values))
