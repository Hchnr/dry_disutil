"""Capture whole fixed-length prefill with a device-selected destination cache slot."""

import torch
import triton
import triton.language as tl
from transformers.cache_utils import Cache, CacheLayerMixin
from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask


@triton.jit
def _seed_slot(
    source_key, source_value, keys, values, keep, destination, length, tail,
    KH, KT, KD, VH, VT, VD,
    CAPACITY: tl.constexpr, LIVE: tl.constexpr, HEADS: tl.constexpr, WIDTH: tl.constexpr,
    PACKED: tl.constexpr, BLOCK_C: tl.constexpr, BLOCK_T: tl.constexpr,
):
    row = tl.load(destination)
    t = tl.program_id(0) * BLOCK_T + tl.arange(0, BLOCK_T)
    i = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
    source_t = length - tail + t
    slot = source_t % CAPACITY
    if PACKED:
        key_coord = tl.load(keep + i, i < LIVE, other=0)
        key_index = (row * LIVE + i[:, None]) * CAPACITY + slot[None, :]
        value_index = (row * HEADS * WIDTH + i[:, None]) * CAPACITY + slot[None, :]
    else:
        key_coord = i
        key_index = (row * CAPACITY + slot[None, :]) * LIVE + i[:, None]
        value_index = (row * CAPACITY + slot[None, :]) * (HEADS * WIDTH) + i[:, None]
    key_mask = (i[:, None] < LIVE) & (t[None, :] < tail)
    value_mask = (i[:, None] < HEADS * WIDTH) & (t[None, :] < tail)
    key = tl.load(
        source_key + (key_coord // WIDTH)[:, None] * KH + source_t[None, :] * KT
        + (key_coord % WIDTH)[:, None] * KD, key_mask, other=0,
    )
    value = tl.load(
        source_value + (i // WIDTH)[:, None] * VH + source_t[None, :] * VT + (i % WIDTH)[:, None] * VD,
        value_mask, other=0,
    )
    tl.store(keys + key_index, key, key_mask)
    tl.store(values + value_index, value, value_mask)


class _GraphSlotPrefillLayer(CacheLayerMixin):
    """Use unchanged native prefill tensors and write their valid tail into a fixed arena."""

    def __init__(self, state, destination, sliding_window, packed):
        super().__init__()
        self.state = state
        self.destination = destination
        self.sliding_window = sliding_window
        self.is_sliding = sliding_window is not None
        self.packed = packed
        self.max_cache_len = state.capacity
        self.max_batch_size = 1
        self.cumulative_length = 0

    def lazy_initialization(self, key_states, value_states):
        self.device = key_states.device
        self.is_initialized = True

    def get_seq_length(self):
        return self.cumulative_length

    def get_max_cache_shape(self):
        return self.sliding_window or -1

    def get_mask_sizes(self, query_length):
        return query_length, 0

    def update(self, key_states, value_states, *args, **kwargs):
        batch, heads, length, width = key_states.shape
        if batch != 1 or self.cumulative_length:
            raise ValueError("Captured prefill expects one full unpadded prefix per cache invocation")
        if not self.is_initialized:
            self.lazy_initialization(key_states, value_states)
        self.cumulative_length = length
        state = self.state
        tail = min(length, state.capacity)
        block_c, block_t = 16, 32
        with torch.cuda.device(key_states.device):
            _seed_slot[(triton.cdiv(tail, block_t), triton.cdiv(heads * width, block_c))](
                key_states, value_states, state.keys, state.values, state.keep, self.destination, length, tail,
                *key_states.stride()[1:], *value_states.stride()[1:],
                state.capacity, state.keep.numel(), heads, width, self.packed, block_c, block_t,
            )
        return key_states.contiguous(), value_states.contiguous()


class SlotPrefillGraph:
    """Replay an unpadded B1 shape and write directly to the chosen B8 slot."""

    @torch.inference_mode()
    def __init__(self, decoder, example, scope):
        if (example.ndim != 2 or example.shape[0] != 1 or example.dtype != torch.long
                or example.device != decoder.device or not 1 < example.shape[1] < decoder.capacity):
            raise ValueError("Expected a nonempty CUDA prefix below the reserved context")
        self.tokens = example.clone()
        self.destination = torch.zeros(1, dtype=torch.int32, device=decoder.device)
        self.batch = decoder.batch
        self.caller = torch.cuda.current_stream(decoder.device)
        self.worker = worker = torch.cuda.Stream(device=decoder.device)
        layers = [_GraphSlotPrefillLayer(state, self.destination, block.self_attn.sliding_window, decoder.packed)
                  for state, block in zip(decoder.states, decoder.model.model.layers, strict=True)]
        cache = Cache(layers=layers)
        self.positions = torch.arange(example.shape[1], device=decoder.device)[None]
        # Under CUDA capture, Transformers deliberately keeps masks that it
        # elides in eager mode. Freeze the eager mask choices for this shape.
        mask_args = {"config": decoder.model.config, "inputs_embeds": decoder.model.get_input_embeddings()(example),
                     "attention_mask": None, "past_key_values": cache, "position_ids": self.positions}
        self.masks = {"full_attention": create_causal_mask(**mask_args),
                      "sliding_attention": create_sliding_window_causal_mask(**mask_args)}
        del mask_args
        worker.wait_stream(self.caller)

        def prefill():
            for layer in layers:
                layer.cumulative_length = 0
            return decoder.model(self.tokens, attention_mask=self.masks, position_ids=self.positions,
                                 past_key_values=cache, use_cache=True, logits_to_keep=1).logits[:, -1]

        self.graph = torch.cuda.CUDAGraph()
        with scope():
            with torch.cuda.stream(worker):
                for _ in range(2):
                    prefill()
            self.caller.wait_stream(worker)
            with torch.cuda.graph(self.graph, stream=worker):
                self.logits = prefill()
        self.caller.wait_stream(worker)
        if any(layer.get_seq_length() != example.shape[1] for layer in layers):
            raise ValueError("Native prefill did not populate every layer")

    @torch.inference_mode()
    def __call__(self, ids, slot):
        if (ids.shape != self.tokens.shape or ids.dtype != self.tokens.dtype or ids.device != self.tokens.device
                or not 0 <= slot < self.batch or torch.cuda.current_stream(ids.device) != self.caller):
            raise ValueError("Use the captured prompt shape, an in-range slot and the original CUDA stream")
        self.tokens.copy_(ids)
        self.destination.fill_(slot)
        self.graph.replay()
        return self.logits
