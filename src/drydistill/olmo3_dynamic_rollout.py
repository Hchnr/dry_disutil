"""Capture the native unpadded OLMo 3 decode mask policy on short sequences."""

import torch
from transformers import DynamicCache

from .qwen_vocab_subspace_runtime import CapturedDynamicDecode


class CapturedOlmo3DynamicDecode(CapturedDynamicDecode):
    """Preserve native mask-free SDPA during single-token CUDA graph capture."""

    @torch.inference_mode()
    def __init__(self, model, prefix, num_steps):
        if (model.training or model.config.model_type != "olmo3"
                or model.config._attn_implementation != "sdpa" or prefix.shape[0] != 1
                or not 1 < prefix.shape[1] < prefix.shape[1] + num_steps < model.config.sliding_window):
            raise ValueError("Expected unpadded B1 OLMo 3 SDPA decode wholly inside the sliding window")

        def keep_native_mask(_module, args, kwargs):
            cache = kwargs.get("past_key_values")
            if not torch.cuda.is_current_stream_capturing() or cache is None:
                return None
            ids = kwargs.get("input_ids")
            if (args or ids is None or ids.shape != (1, 1) or kwargs.get("attention_mask") is not None
                    or kwargs.get("position_ids") is not None or type(cache) is not DynamicCache
                    or cache.get_seq_length() + 1 >= model.config.sliding_window):
                raise ValueError("The captured decode call escaped the native mask-free SDPA conditions")
            # At the newest real position every occupied KV entry is visible.
            # Supplying the eager mask mapping keeps SDPA's native dispatch.
            kwargs = {**kwargs, "attention_mask": {"full_attention": None, "sliding_attention": None}}
            return args, kwargs

        handle = model.register_forward_pre_hook(keep_native_mask, with_kwargs=True)
        try:
            super().__init__(model, prefix, num_steps)
        finally:
            handle.remove()
