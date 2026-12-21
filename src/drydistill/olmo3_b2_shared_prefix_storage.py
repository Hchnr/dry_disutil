"""An optional native prefill graph that writes directly into the B2 decode arena."""

import torch
from transformers import DynamicCache
from transformers.cache_utils import DynamicLayer

from .olmo3_b2_dynamic_native import CapturedOlmo3NativeB2Prefill, check_layout
from .olmo3_b2_kv_arena import CapturedOlmo3B2ArenaDecode
from .qwen_vocab_subspace_runtime import cache_tensors


class _PrefixWriteLayer(DynamicLayer):
    def __init__(self, original, seeds):
        super().__init__()
        self.is_sliding = original.is_sliding
        self.seeds = seeds

    def update(self, key_states, value_states, *args, **kwargs):
        if self.is_initialized:
            raise ValueError("This cache is a single prefill writer, not an append cache")
        for dst, src in zip(self.seeds, (key_states, value_states), strict=True):
            if dst.shape != src.shape or dst.dtype != src.dtype or dst.device != src.device:
                raise ValueError("The prefill projection differs from the registered arena prefix")
            dst.copy_(src)
        self.keys, self.values = self.seeds
        self.dtype, self.device = self.keys.dtype, self.keys.device
        self.is_initialized = True
        return self.keys, self.values


class CapturedOlmo3B2AttachedPrefill(CapturedOlmo3NativeB2Prefill):
    """Preserve the active native SDPA dimensions without a second persistent prefix cache."""

    @torch.inference_mode()
    def __init__(self, model, example, scope, seeds):
        check_layout(model, example)
        self.model = model
        self.caller = torch.cuda.current_stream(model.device)
        self.hidden = model.get_input_embeddings()(example).clone()
        side = torch.cuda.Stream(device=model.device)
        side.wait_stream(self.caller)
        mask = {"full_attention": None, "sliding_attention": None}

        def new_writer():
            cache = DynamicCache(config=model.config)
            cache.layers = [_PrefixWriteLayer(layer, pair) for layer, pair in zip(cache.layers, seeds, strict=True)]
            return cache

        with scope():
            with torch.cuda.stream(side):
                for _ in range(2):
                    model(inputs_embeds=self.hidden, attention_mask=mask, past_key_values=new_writer(),
                          use_cache=True, logits_to_keep=1)
            self.caller.wait_stream(side)
            self.graph = torch.cuda.CUDAGraph()
            writer = new_writer()
            with torch.cuda.graph(self.graph, stream=side):
                self.output = model(inputs_embeds=self.hidden, attention_mask=mask, past_key_values=writer,
                                    use_cache=True, logits_to_keep=1)
        if self.output.past_key_values.get_seq_length() != example.shape[1]:
            raise ValueError("The prefill did not publish the expected arena prefix")


class CapturedOlmo3B2AttachedDecode(CapturedOlmo3B2ArenaDecode):
    """Replay only against a prefill whose published K/V tensors are the graph's seed views."""

    def bind_prefill(self, prefill):
        cache = prefill.output.past_key_values
        if cache.get_seq_length() != self.length:
            raise ValueError("The prefill did not target the registered prefix length")
        for stored, actual in zip(self.seed_tensors, cache_tensors(cache), strict=True):
            if any(x is not y for x, y in zip(stored, actual, strict=True)):
                raise ValueError("The prefill's published K/V must alias the decode seed views")
        self.prefill_cache = cache

    def replay(self, prefill, first, suffix):
        if prefill.past_key_values is not self.prefill_cache:
            raise ValueError("A shared arena only accepts its attached prefill graph")
        self.first.copy_(first)
        self.greedy.fill_(suffix is None)
        if suffix is not None:
            self.forced.copy_(suffix)
        self.graph.replay()
        return self.outputs, self.decoded
