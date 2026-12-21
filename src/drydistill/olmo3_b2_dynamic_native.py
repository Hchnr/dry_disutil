"""Opt-in graph capture for two equal-length native OLMo 3 requests."""

import torch
from transformers import DynamicCache

from .qwen_vocab_subspace_runtime import CapturedDynamicDecode, cache_tensors, without_eos


def check_layout(model,prefix,steps=0):
    if (model.training or model.config.model_type!="olmo3" or model.config._attn_implementation!="sdpa"
        or prefix.shape[0]!=2 or prefix.device!=model.device or prefix.dtype!=torch.long
        or not 1<prefix.shape[1] or prefix.shape[1]+steps>=model.config.sliding_window):
        raise ValueError("Expected equal-length native B2 input and all positions inside the sliding window")


class CapturedOlmo3NativeB2Decode(CapturedDynamicDecode):
    """Keep native DynamicCache shapes and per-row greedy dependencies."""

    @torch.inference_mode()
    def __init__(self,model,prefix,steps,scope):
        check_layout(model,prefix,steps)
        self.model=model
        self.length=prefix.shape[1]
        self.num_steps=steps
        self.eos=model.config.eos_token_id

        def newest_without_mask(_module,args,kwargs):
            cache=kwargs.get("past_key_values")
            if not torch.cuda.is_current_stream_capturing() or cache is None:
                return None
            ids=kwargs.get("input_ids")
            if (args or ids is None or ids.shape!=(2,1) or kwargs.get("attention_mask") is not None
                or kwargs.get("position_ids") is not None or type(cache) is not DynamicCache
                or cache.get_seq_length()+1>=model.config.sliding_window):
                raise ValueError("B2 capture departed from the complete, unpadded prefix visibility condition")
            return args,{**kwargs,"attention_mask":{"full_attention":None,"sliding_attention":None}}

        handle=model.register_forward_pre_hook(newest_without_mask,with_kwargs=True)
        try:
            with scope():
                prefill=model(input_ids=prefix,use_cache=True,logits_to_keep=1)
                cache=prefill.past_key_values
                self.seed_tensors=cache_tensors(cache)
                self.first=without_eos(prefill.logits,self.eos).clone()
                self.forced=prefix.new_zeros((steps,2,1))
                self.greedy=prefix.new_zeros((),dtype=torch.bool)
                self.outputs=prefill.logits.new_empty((steps,2,1,prefill.logits.shape[-1]))
                self.decoded=self.forced.clone()
                caller=torch.cuda.current_stream(prefix.device)
                side=torch.cuda.Stream(device=prefix.device)
                side.wait_stream(caller)
                with torch.cuda.stream(side):
                    warm=model(input_ids=prefix,use_cache=True,logits_to_keep=1)
                    token=without_eos(warm.logits,self.eos)
                    for _ in range(steps):
                        warm=model(input_ids=token,past_key_values=warm.past_key_values,use_cache=True,logits_to_keep=1)
                        token=without_eos(warm.logits,self.eos)
                    del warm
                caller.wait_stream(side)
                self.graph=torch.cuda.CUDAGraph()
                with torch.cuda.graph(self.graph,stream=side):
                    token=self.first
                    for i in range(steps):
                        ids=torch.where(self.greedy,token,self.forced[i])
                        out=model(input_ids=ids,past_key_values=cache,use_cache=True,logits_to_keep=1)
                        cache=out.past_key_values
                        self.outputs[i].copy_(out.logits)
                        token=without_eos(out.logits,self.eos)
                        self.decoded[i].copy_(token)
                self.final_cache=cache
        finally:
            handle.remove()
        if self.final_cache.get_seq_length()!=self.length+steps:
            raise ValueError("The B2 dynamic graph changed the occupied sequence length")


class CapturedOlmo3NativeB2Prefill:
    """Capture native causal SDPA on a fixed embedded B2 prefix buffer."""

    @torch.inference_mode()
    def __init__(self,model,example,scope):
        check_layout(model,example)
        self.model=model
        self.caller=torch.cuda.current_stream(model.device)
        self.hidden=model.get_input_embeddings()(example).clone()
        side=torch.cuda.Stream(device=model.device)
        side.wait_stream(self.caller)
        cache=DynamicCache(config=model.config)
        mask={"full_attention":None,"sliding_attention":None}
        with scope():
            with torch.cuda.stream(side):
                empty=self.hidden.new_empty(0)
                for layer in cache.layers:
                    layer.lazy_initialization(empty,empty)
                for _ in range(2):
                    model(inputs_embeds=self.hidden,attention_mask=mask,use_cache=True,logits_to_keep=1)
            self.caller.wait_stream(side)
            self.graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph,stream=side):
                self.output=model(inputs_embeds=self.hidden,attention_mask=mask,past_key_values=cache,
                                  use_cache=True,logits_to_keep=1)
        if self.output.past_key_values.get_seq_length()!=example.shape[1]:
            raise ValueError("B2 prefill graph did not produce all expected KV positions")

    def __call__(self,embedding):
        if (embedding.shape!=self.hidden.shape or embedding.dtype!=self.hidden.dtype
            or embedding.device!=self.hidden.device or torch.cuda.current_stream()!=self.caller):
            raise ValueError("B2 prefix embedding differs from the registered graph shape or stream")
        self.hidden.copy_(embedding)
        self.graph.replay()
        return self.output
