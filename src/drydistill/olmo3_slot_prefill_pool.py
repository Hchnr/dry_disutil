"""Run serial, independent prefill graphs with shared temporary CUDA memory."""

from dataclasses import dataclass

import torch
import triton
import triton.language as tl
from transformers.cache_utils import Cache
from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask

from drydistill.olmo3_slot_prefill_graph import _GraphSlotPrefillLayer


@triton.jit
def _publish_logits(source, output, slot, WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.load(slot)
    col = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    value = tl.load(source + col, col < WIDTH, other=0)
    tl.store(output + row * WIDTH + col, value, col < WIDTH)


@dataclass
class _Shape:
    graph: torch.cuda.CUDAGraph
    tokens: torch.Tensor
    positions: torch.Tensor
    masks: dict[str, torch.Tensor | None]


class SlotPrefillGraphPool:
    """Share graph scratch across known lengths on a single serialized caller stream.

    Logits and ring K/V live outside the graph pool. A returned logit row is
    valid until its slot is reused. The caller keeps the model's captured
    weights and hooks alive and drains the replay stream before teardown.
    """

    @torch.inference_mode()
    def __init__(self, decoder, examples, scope, fallback):
        self.decoder = decoder
        self.fallback = fallback
        self.caller = torch.cuda.current_stream(decoder.device)
        self.worker = torch.cuda.Stream(device=decoder.device)
        self.pool = torch.cuda.graph_pool_handle()
        self.slot = torch.zeros(1, dtype=torch.int32, device=decoder.device)
        vocab = decoder.model.config.vocab_size
        self.output = torch.empty((decoder.batch, vocab), device=decoder.device, dtype=decoder.model.dtype)
        self.entries = {}

        # Start with the largest workspace, then reuse its free blocks.
        with scope():
            for length, ids in sorted(examples.items(), reverse=True):
                self._validate(ids, 0)
                if ids.shape[1] != length:
                    raise ValueError("The requested length and capture example differ")
                self.entries[length] = self._capture(ids)

    def _capture(self, ids):
        decoder = self.decoder
        model = decoder.model
        tokens = ids.clone()
        positions = torch.arange(ids.shape[1], device=ids.device)[None]
        layers = [_GraphSlotPrefillLayer(state, self.slot, block.self_attn.sliding_window, decoder.packed)
                  for state, block in zip(decoder.states, model.model.layers, strict=True)]
        cache = Cache(layers=layers)
        # Materialize config-dependent masks outside graph capture to preserve
        # the eager SDPA backend and keep mask storage outside the shared pool.
        mask_args = {"config": model.config, "inputs_embeds": model.get_input_embeddings()(ids),
                     "attention_mask": None, "past_key_values": cache, "position_ids": positions}
        masks = {"full_attention": create_causal_mask(**mask_args),
                 "sliding_attention": create_sliding_window_causal_mask(**mask_args)}
        del mask_args

        def prefill():
            for layer in layers:
                layer.cumulative_length = 0
            result = model(tokens, attention_mask=masks, position_ids=positions, past_key_values=cache,
                           use_cache=True, logits_to_keep=1).logits[:, -1]
            width = self.output.shape[1]
            _publish_logits[(triton.cdiv(width, 512),)](result, self.output, self.slot, width, 512)

        self.worker.wait_stream(self.caller)
        with torch.cuda.stream(self.worker):
            for _ in range(2):
                prefill()
        self.caller.wait_stream(self.worker)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, pool=self.pool, stream=self.worker):
            prefill()
        self.caller.wait_stream(self.worker)
        if any(layer.get_seq_length() != ids.shape[1] for layer in layers):
            raise ValueError("Native prefill did not populate every layer")
        return _Shape(graph, tokens, positions, masks)

    def _validate(self, ids, slot):
        d = self.decoder
        if (ids.ndim != 2 or ids.shape[0] != 1 or ids.dtype != torch.long or ids.device != d.device
                or not 0 < ids.shape[1] < d.capacity or not 0 <= slot < d.batch
                or torch.cuda.current_stream(ids.device) != self.caller):
            raise ValueError("Use a full unpadded prefix, an in-range slot and the original CUDA stream")

    @torch.inference_mode()
    def __call__(self, ids, slot):
        self._validate(ids, slot)
        shape = self.entries.get(ids.shape[1])
        if shape is None:
            return self.fallback(ids, slot)
        shape.tokens.copy_(ids)
        self.slot.fill_(slot)
        shape.graph.replay()
        return self.output[slot:slot + 1]
