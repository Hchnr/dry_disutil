"""Use real single-row CUDA graph inputs and dispatch serialized B1/B2 episodes."""

from contextlib import ExitStack, contextmanager
from threading import Lock

import audit_olmo32b_spectral_decode as audit
import bench_olmo32b_static_gather_decode as gather
import olmo32b_split_decoder_graph as split
import torch

from drydistill.compact_projection_prefill import _RestoreProjection


SINGLE = (1, 1, 5120)


class SingleRestore:
    def __init__(self, module):
        self.module = module
        self.restoration = _RestoreProjection(module)

    def forward(self, hidden):
        if (tuple(hidden.shape) == SINGLE and hidden.device == self.module.weight.device and
                hidden.dtype == self.module.weight.dtype and hidden.is_contiguous()):
            return self.restoration.forward(hidden)
        return self.restoration.eager(hidden)


class SingleGather(gather.StaticGather):
    def __init__(self, model):
        self.entries = [SingleRestore(getattr(layer.self_attn, f"{side}_proj"))
                        for layer in model.model.layers for side in ("q", "k")]
        if len(self.entries) != 128:
            raise ValueError("Expected all 64 compact decoder blocks")
        with self.projections():
            self.runtime = audit.spectral.previous.control.existing.CompactPairPrefill(model, batch=1)
        self.decode = self.runtime.decode


class SingleBlock(split.Block):
    def __init__(self, layer, stream):
        self.layer = layer
        self.attention = layer.self_attn
        self.layer_attribute, self.attention_attribute = map(split.forward_attribute, (layer, self.attention))
        self.native_layer = getattr(layer, self.layer_attribute)
        self.native_attention = getattr(self.attention, self.attention_attribute)
        self.q, self.k = map(SingleRestore, (self.attention.q_proj, self.attention.k_proj))
        weight = self.attention.q_proj.weight
        self.device, self.dtype = weight.device, weight.dtype
        if (type(layer) is not split.olmo.Olmo3DecoderLayer or self.attention.config._attn_implementation != "sdpa" or
                self.attention.head_dim != 128 or self.dtype != torch.bfloat16 or
                any(p.device != self.device or p.dtype != self.dtype for p in layer.parameters())):
            raise ValueError("The B1 graphs require the sealed OLMo 32B BF16 SDPA layout")
        self.before = split.Graph(self.before_attention, (SINGLE, split.POSITION, split.POSITION), weight, stream)
        self.after = split.Graph(self.after_attention, (SINGLE, SINGLE), weight, stream)
        self.requesting = False
        self.used_before = False

    def layer_forward(self, hidden_states, attention_mask=None, position_ids=None, past_key_values=None,
                      use_cache=False, position_embeddings=None, **kwargs):
        if (not self.matches(hidden_states, SINGLE) or self.layer.training or attention_mask is not None or
                kwargs.get("output_attentions") or type(past_key_values) is not split.DynamicCache or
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
        return self.after.run(hidden_states, context.reshape(SINGLE).contiguous())


class SingleSplit(split.SplitDecoderGraphs):
    @torch.inference_mode()
    def __init__(self, model):
        if model.training or len(model.model.layers) != 64:
            raise ValueError("Expected a serialized OLMo 32B evaluation model")
        devices = {layer.self_attn.q_proj.weight.device for layer in model.model.layers}
        if any(d.type != "cuda" or torch.cuda.get_device_capability(d) != (9, 0) for d in devices):
            raise ValueError("The validated B1 path uses H100 SM90")
        self.callers = {d: torch.cuda.current_stream(d) for d in devices}
        streams = {d: torch.cuda.Stream(d) for d in devices}
        for d, stream in streams.items():
            stream.wait_stream(self.callers[d])
        self.blocks = []
        for layer in model.model.layers:
            d = layer.self_attn.q_proj.weight.device
            with torch.cuda.device(d):
                self.blocks.append(SingleBlock(layer, streams[d]))
        for d, caller in self.callers.items():
            caller.wait_stream(streams[d])
        self.active_run = False


class ActiveBatch:
    """Scope one model to the actual active rows without adding dummy rows."""

    def __init__(self, model):
        self.gather = {1: SingleGather(model), 2: gather.StaticGather(model)}
        self.split = {1: SingleSplit(model), 2: split.SplitDecoderGraphs(model)}
        self.prefill = audit.CompactGQAPrefillEpilogue(model, self.gather[1].runtime)
        self.serial = Lock()

    @property
    def counts(self):
        return (self.prefill.calls, self.gather[1].decode.replays, self.gather[2].decode.replays,
                *self.split[1].calls, *self.split[2].calls)

    @contextmanager
    def active(self, batch, *, use_split):
        if not self.serial.acquire(blocking=False):
            raise ValueError("This model instance has another active graph scope")
        try:
            with ExitStack() as stack:
                if batch in self.gather:
                    stack.enter_context(self.gather[batch].active())
                    stack.enter_context(self.prefill.active())
                    if use_split:
                        stack.enter_context(self.split[batch].active())
                yield
        finally:
            self.serial.release()
