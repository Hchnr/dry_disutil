"""Capture fixed-length native OLMo 3 prefill after ordinary token embedding."""

import torch
from transformers import DynamicCache


class CapturedOlmo3EmbeddedPrefill:
    """Lend one native prefill result on the capture stream until the next replay."""

    @torch.inference_mode()
    def __init__(self, model, example, scope):
        if (model.training or model.config.model_type != "olmo3"
                or model.config._attn_implementation != "sdpa" or model.device.type != "cuda"
                or example.device != model.device or example.dtype != torch.long
                or example.ndim != 2 or example.shape[0] != 1
                or not 1 < example.shape[1] < model.config.sliding_window):
            raise ValueError("Expected fixed unpadded B1 OLMo 3 prefill strictly below the sliding window")
        self.model = model
        self.token_shape = example.shape
        self.caller = torch.cuda.current_stream(model.device)
        self.hidden = model.get_input_embeddings()(example).clone()
        if self.hidden.dtype != torch.bfloat16:
            raise ValueError("Expected the original BF16 embedding output")
        side = torch.cuda.Stream(device=model.device)
        side.wait_stream(self.caller)
        cache = DynamicCache(config=model.config)
        # Both native mask builders elide the explicit mask for an unpadded
        # initial causal prefix shorter than the sliding window.
        native_mask = {"full_attention": None, "sliding_attention": None}
        with scope():
            with torch.cuda.stream(side):
                empty = self.hidden.new_empty(0)
                for layer in cache.layers:
                    layer.lazy_initialization(empty, empty)
                for _ in range(2):
                    model(inputs_embeds=self.hidden, attention_mask=native_mask, use_cache=True, logits_to_keep=1)
            self.caller.wait_stream(side)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=side):
                self.output = model(inputs_embeds=self.hidden, attention_mask=native_mask, past_key_values=cache,
                                    use_cache=True, logits_to_keep=1)
        if self.output.past_key_values.get_seq_length() != self.token_shape[1]:
            raise ValueError("Expected a complete native cache from the captured prefilling call")

    @torch.inference_mode()
    def __call__(self, tokens):
        if (tokens.shape != self.token_shape or tokens.dtype != torch.long or tokens.device != self.hidden.device
                or torch.cuda.current_stream(tokens.device) != self.caller):
            raise ValueError("Reuse the original short prefix shape, device, stream and dtype")
        fresh = self.model.get_input_embeddings()(tokens)
        self.hidden.copy_(fresh)
        self.graph.replay()
        # The paired decode graph only copies these K/V bytes to its own
        # storage. Callers must consume the result before another replay.
        return self.output
