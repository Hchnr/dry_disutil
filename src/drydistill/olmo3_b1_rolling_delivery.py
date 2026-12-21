"""Private B1 CUDA-graph lanes for mixed-length OLMo 3 requests."""

from contextlib import nullcontext

import torch
from transformers import DynamicCache

from .olmo3_b2_kv_arena import _arena
from .olmo3_b2_shared_prefix_storage import _PrefixWriteLayer
from .qwen_vocab_subspace_runtime import cache_tensors, without_eos


_NATIVE_MASK = {"full_attention": None, "sliding_attention": None}


class RollingOlmo3Request:
    """Reuse one shape in a lane as soon as its previous delivery event completes."""

    @torch.inference_mode()
    def __init__(self, model, example, tokens, prefill_scope, embed, decode_scope=nullcontext, *, attached=True):
        n = example.shape[-1]
        if (model.training or model.config.model_type != "olmo3" or model.config._attn_implementation != "sdpa"
                or example.shape != (1, n) or example.dtype != torch.long or example.device != model.device
                or not 1 < n < n + tokens - 1 < model.config.sliding_window):
            raise ValueError("Expected unpadded native B1 OLMo 3 inside the sliding window")
        self.model = model
        self.length = n
        self.tokens = tokens
        self.embed = embed
        self.prefill_scope = prefill_scope
        # The captured kernels keep raw addresses of the optional paired projection buffers.
        self.decode_scope = decode_scope
        self.stream = torch.cuda.current_stream(model.device)
        self.attached = attached
        steps = tokens - 1
        sample = model(input_ids=example, use_cache=True, logits_to_keep=1)
        arena = _arena(sample.past_key_values, n + steps)
        self.seeds = cache_tensors(arena)
        self.first = without_eos(sample.logits, model.config.eos_token_id).clone()
        self.scores = sample.logits.new_empty((steps, *sample.logits.shape))
        self.ids = example.new_empty((steps, 1, 1))
        self.forced = torch.zeros_like(self.ids)
        self.greedy = example.new_zeros((), dtype=torch.bool)
        side = torch.cuda.Stream(device=model.device)
        side.wait_stream(self.stream)

        def roll(cache, first, capture):
            token = first
            for i in range(steps):
                inp = torch.where(self.greedy, token, self.forced[i]) if capture else token
                output = model(input_ids=inp, past_key_values=cache, attention_mask=_NATIVE_MASK,
                               use_cache=True, logits_to_keep=1)
                token = without_eos(output.logits, model.config.eos_token_id)
                if capture:
                    self.scores[i].copy_(output.logits)
                    self.ids[i].copy_(token)

        with self.decode_scope():
            with torch.cuda.stream(side):
                warm = model(input_ids=example, use_cache=True, logits_to_keep=1)
                roll(_arena(warm.past_key_values, n + steps), self.first, False)
                del warm
            self.stream.wait_stream(side)
            self.decode_graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.decode_graph, stream=side):
                roll(arena, self.first, True)
        self.final_cache = arena
        self.prefill_graph = None
        if attached:
            self.hidden = model.get_input_embeddings()(example).clone()

            def writer():
                cache = DynamicCache(config=model.config)
                cache.layers = [_PrefixWriteLayer(layer, pair)
                                for layer, pair in zip(cache.layers, self.seeds, strict=True)]
                return cache

            def prefill(cache):
                return model(inputs_embeds=self.hidden, attention_mask=_NATIVE_MASK, past_key_values=cache,
                             use_cache=True, logits_to_keep=1)

            side.wait_stream(self.stream)
            with prefill_scope():
                with torch.cuda.stream(side):
                    prefill(writer())
                    prefill(writer())
                self.stream.wait_stream(side)
                self.prefill_graph = torch.cuda.CUDAGraph()
                cache = writer()
                with torch.cuda.graph(self.prefill_graph, stream=side):
                    self.prefill_output = prefill(cache)
            if any(a is not b for left, right in zip(self.seeds, cache_tensors(cache), strict=True)
                   for a, b in zip(left, right, strict=True)):
                raise ValueError("Prefill did not publish the occupied decoder storage")
        if arena.get_seq_length() != n + steps:
            raise ValueError("Captured decoder failed to publish the full native cache extent")
        self.ready_id = torch.empty(1, dtype=torch.long, pin_memory=True)
        self.delivered_tail = torch.empty(steps, dtype=torch.long, pin_memory=True)

    def prefill(self, cpu):
        if torch.cuda.current_stream(self.model.device) != self.stream or cpu.shape != (1, self.length):
            raise ValueError("Use the original lane stream and exact registered token extent")
        hidden = self.embed(cpu)
        if self.prefill_graph is not None:
            self.hidden.copy_(hidden)
            self.prefill_graph.replay()
            return self.prefill_output
        with self.prefill_scope():
            return self.model(inputs_embeds=hidden, use_cache=True, logits_to_keep=1)

    def replay(self, prefill, first, suffix):
        cache = prefill.past_key_values
        if cache.get_seq_length() != self.length:
            raise ValueError("Unexpected occupied prefix extent")
        if self.prefill_graph is None:
            for target, source in zip(self.seeds, cache_tensors(cache), strict=True):
                for dst, src in zip(target, source, strict=True):
                    dst.copy_(src)
        elif prefill is not self.prefill_output:
            raise ValueError("An attached arena can only continue from its own registered prefill")
        self.first.copy_(first)
        self.greedy.fill_(suffix is None)
        if suffix is not None:
            self.forced.copy_(suffix)
        self.decode_graph.replay()
        return self.scores, self.ids
