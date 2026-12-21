"""Fixed-capacity KV storage with active-length SDPA views for captured OLMo B2."""

import torch
from transformers import DynamicCache
from transformers.cache_utils import DynamicLayer

from .olmo3_b2_dynamic_native import check_layout
from .qwen_vocab_subspace_runtime import CapturedDynamicDecode, cache_tensors, without_eos


class _ArenaLayer(DynamicLayer):
    def __init__(self, source, capacity):
        super().__init__()
        self.is_sliding = source.is_sliding
        keys, values = source.keys, source.values
        if keys.shape != values.shape or keys.dtype != torch.bfloat16 or keys.shape[-2] >= capacity:
            raise ValueError("Expected occupied BF16 native KV and room for a captured append")
        self.key_arena = keys.new_empty((*keys.shape[:-2], capacity, keys.shape[-1]))
        self.value_arena = values.new_empty(self.key_arena.shape)
        start = keys.shape[-2]
        self.keys = self.key_arena[..., :start, :]
        self.values = self.value_arena[..., :start, :]
        self.keys.copy_(keys)
        self.values.copy_(values)
        self.dtype, self.device = keys.dtype, keys.device
        self.is_initialized = True

    def update(self, key_states, value_states, *args, **kwargs):
        start = self.keys.shape[-2]
        stop = start + 1
        wanted = (*self.keys.shape[:-2], 1, self.keys.shape[-1])
        if key_states.shape != wanted or value_states.shape != wanted or stop > self.key_arena.shape[-2]:
            raise ValueError("KV arena accepts one native step at a registered static position")
        self.key_arena[..., start:stop, :].copy_(key_states)
        self.value_arena[..., start:stop, :].copy_(value_states)
        self.keys = self.key_arena[..., :stop, :]
        self.values = self.value_arena[..., :stop, :]
        return self.keys, self.values


def _arena(cache, capacity):
    if type(cache) is not DynamicCache or capacity <= cache.get_seq_length():
        raise ValueError("The captured OLMo KV arena requires a native DynamicCache prefix")
    cache.layers = [_ArenaLayer(layer, capacity) for layer in cache.layers]
    return cache


class CapturedOlmo3B2ArenaDecode(CapturedDynamicDecode):
    """Keep original SDPA sequence lengths while writing only the newest K/V row."""

    @torch.inference_mode()
    def __init__(self, model, prefix, steps, scope):
        check_layout(model, prefix, steps)
        self.model = model
        self.length = prefix.shape[1]
        self.num_steps = steps
        self.eos = model.config.eos_token_id
        capacity = self.length + steps
        caller = torch.cuda.current_stream(prefix.device)
        side = torch.cuda.Stream(device=prefix.device)
        mask = {"full_attention": None, "sliding_attention": None}
        with scope():
            prefill = model(input_ids=prefix, use_cache=True, logits_to_keep=1)
            cache = _arena(prefill.past_key_values, capacity)
            self.seed_tensors = cache_tensors(cache)
            self.first = without_eos(prefill.logits, self.eos).clone()
            self.forced = prefix.new_zeros((steps, 2, 1))
            self.greedy = prefix.new_zeros((), dtype=torch.bool)
            self.outputs = prefill.logits.new_empty((steps, 2, 1, prefill.logits.shape[-1]))
            self.decoded = self.forced.clone()
            side.wait_stream(caller)
            with torch.cuda.stream(side):
                warm = model(input_ids=prefix, use_cache=True, logits_to_keep=1)
                warm_cache = _arena(warm.past_key_values, capacity)
                token = without_eos(warm.logits, self.eos)
                for _ in range(steps):
                    warm = model(input_ids=token, past_key_values=warm_cache, attention_mask=mask,
                                 use_cache=True, logits_to_keep=1)
                    token = without_eos(warm.logits, self.eos)
                del warm, warm_cache
            caller.wait_stream(side)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=side):
                token = self.first
                for i in range(steps):
                    ids = torch.where(self.greedy, token, self.forced[i])
                    out = model(input_ids=ids, past_key_values=cache, attention_mask=mask,
                                use_cache=True, logits_to_keep=1)
                    self.outputs[i].copy_(out.logits)
                    token = without_eos(out.logits, self.eos)
                    self.decoded[i].copy_(token)
        self.final_cache = cache
        if self.final_cache.get_seq_length() != capacity:
            raise ValueError("KV arena did not capture the original active length for the last step")

    def replay(self, prefill, first, suffix):
        if prefill.past_key_values.get_seq_length() != self.length:
            raise ValueError("Decode storage requires the registered prefix length")
        for stored, observed in zip(self.seed_tensors, cache_tensors(prefill.past_key_values), strict=True):
            for dst, src in zip(stored, observed, strict=True):
                if dst.shape != src.shape or dst.dtype != src.dtype or dst.device != src.device:
                    raise ValueError("Prefill KV does not fit the seed view")
                dst.copy_(src)
        self.first.copy_(first)
        self.greedy.fill_(suffix is None)
        if suffix is not None:
            self.forced.copy_(suffix)
        self.graph.replay()
        return self.outputs, self.decoded
