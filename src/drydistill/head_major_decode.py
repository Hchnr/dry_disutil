"""Fixed-address OLMo decoding over a transposed ragged Key cache."""

from dataclasses import dataclass

import torch
import triton
import triton.language as tl
from transformers.cache_utils import Cache, CacheLayerMixin
from transformers.models.olmo3.modeling_olmo3 import apply_rotary_pos_emb

from .olmo_rope import olmo_layer_rope
from .packed_attention_kernels import _merge_tiles
from .packed_decode import normalized_projection
from .static_packed_decode import StaticDecoder, StaticLayer


@triton.jit
def _accumulate(
    query, keys, values, starts, coordinates, positions, partial, maxima, totals,
    CAPACITY: tl.constexpr, LIVE: tl.constexpr, HEADS: tl.constexpr, GROUP: tl.constexpr,
    WIDTH: tl.constexpr, SPLITS: tl.constexpr, SCALE: tl.constexpr, BLOCK_T: tl.constexpr,
    BLOCK_D: tl.constexpr, SKIP_EMPTY: tl.constexpr,
):
    split, head, batch = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    length = tl.minimum(tl.load(positions + batch) + 1, CAPACITY)
    if not SKIP_EMPTY or split * BLOCK_T < length:
        kv_head = head // GROUP
        left = tl.load(starts + kv_head)
        right = tl.load(starts + kv_head + 1)
        channels = tl.arange(0, BLOCK_D)
        slots = split * BLOCK_T + tl.arange(0, BLOCK_T)
        valid_t = slots < length
        valid_k = channels < right - left
        valid_v = channels < WIDTH
        coord = tl.load(coordinates + kv_head * WIDTH + channels, valid_k, other=0)
        q = tl.load(query + (batch * HEADS + head) * WIDTH + coord, valid_k, other=0).to(tl.float32)
        k = tl.load(
            keys + (batch * LIVE + left + channels[:, None]) * CAPACITY + slots[None, :],
            valid_k[:, None] & valid_t[None, :], other=0,
        ).to(tl.float32)
        scores = tl.sum(k * q[:, None], axis=0) * SCALE
        scores = tl.where(valid_t, scores, -float("inf"))
        maximum = tl.max(scores, axis=0)
        weights = tl.exp(scores - tl.where(maximum == -float("inf"), 0.0, maximum))
        v = tl.load(
            values + ((batch * (HEADS // GROUP) + kv_head) * WIDTH + channels[:, None]) * CAPACITY + slots[None, :],
            valid_v[:, None] & valid_t[None, :], other=0,
        ).to(tl.float32)
        output = tl.sum(v * weights[None, :], axis=1)
        slot = (batch * HEADS + head) * SPLITS + split
        tl.store(partial + slot * WIDTH + channels, output, valid_v)
        tl.store(maxima + slot, maximum)
        tl.store(totals + slot, tl.sum(weights, axis=0))


@triton.jit
def _write_step(
    key, value, key_cache, value_cache, keep, positions,
    CAPACITY: tl.constexpr, WIDTH: tl.constexpr, LIVE: tl.constexpr, BLOCK: tl.constexpr,
):
    batch = tl.program_id(1)
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    position = tl.load(positions + batch) % CAPACITY
    source = tl.load(keep + i, i < LIVE, other=0)
    k = tl.load(key + batch * WIDTH + source, i < LIVE, other=0)
    v = tl.load(value + batch * WIDTH + i, i < WIDTH, other=0)
    tl.store(key_cache + (batch * LIVE + i) * CAPACITY + position, k, i < LIVE)
    tl.store(value_cache + (batch * WIDTH + i) * CAPACITY + position, v, i < WIDTH)


def store_head_major_step(key, value, keys, values, keep, positions):
    batch, live, capacity = keys.shape
    width = values.shape[1] * values.shape[2]
    block = 128
    with torch.cuda.device(key.device):
        _write_step[(triton.cdiv(max(live, width), block), batch)](
            key, value, keys, values, keep, positions, capacity, width, live, block,
        )


@triton.jit
def _rotary(input, cos, sin, position, row, i, mask, WIDTH: tl.constexpr):
    dim = i % WIDTH
    partner = tl.where(dim < WIDTH // 2, i + WIDTH // 2, i - WIDTH // 2)
    a = tl.load(input + row + i, mask, other=0).to(tl.float32)
    b = tl.load(input + row + partner, mask, other=0).to(tl.float32)
    b = tl.where(dim < WIDTH // 2, -b, b)
    c = tl.load(cos + position * WIDTH + dim).to(tl.float32)
    s = tl.load(sin + position * WIDTH + dim).to(tl.float32)
    # Match the separate PyTorch low-precision products before their addition.
    if input.dtype.element_ty == tl.bfloat16:
        a, b = tl.inline_asm_elementwise(
            "{ .reg .b16 lo, hi; cvt.rn.bf16.f32 lo, $2; cvt.rn.bf16.f32 hi, $3; "
            "cvt.f32.bf16 $0, lo; cvt.f32.bf16 $1, hi; }",
            constraints="=f,=f,f,f", args=[a * c, b * s], dtype=(tl.float32, tl.float32), is_pure=True, pack=1,
        )
    else:
        a = (a * c).to(input.dtype.element_ty).to(tl.float32)
        b = (b * s).to(input.dtype.element_ty).to(tl.float32)
    return a + b


@triton.jit
def _rotate_and_store(
    q, k, v, q_out, key_cache, value_cache, keep, positions, cos, sin,
    CAPACITY: tl.constexpr, QSIZE: tl.constexpr, KSIZE: tl.constexpr, LIVE: tl.constexpr,
    WIDTH: tl.constexpr, BLOCK: tl.constexpr,
):
    batch = tl.program_id(1)
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    position = tl.load(positions + batch)
    slot = position % CAPACITY
    query = _rotary(q, cos, sin, position, batch * QSIZE, i, i < QSIZE, WIDTH)
    tl.store(q_out + batch * QSIZE + i, query, i < QSIZE)
    source = tl.load(keep + i, i < LIVE, other=0)
    key = _rotary(k, cos, sin, position, batch * KSIZE, source, i < LIVE, WIDTH)
    value = tl.load(v + batch * KSIZE + i, i < KSIZE, other=0)
    tl.store(key_cache + (batch * LIVE + i) * CAPACITY + slot, key, i < LIVE)
    tl.store(value_cache + (batch * KSIZE + i) * CAPACITY + slot, value, i < KSIZE)


def rotate_and_store(query, key, value, keys, values, keep, positions, tables):
    batch, live, cap = keys.shape
    width = query.shape[-1]
    qsize, ksize = query.shape[2] * width, key.shape[2] * width
    output = torch.empty_like(query)
    block = 128
    with torch.cuda.device(query.device):
        _rotate_and_store[(triton.cdiv(max(qsize, ksize), block), batch)](
            query, key, value, output, keys, values, keep, positions, *tables,
            cap, qsize, ksize, live, width, block, enable_fp_fusion=False,
        )
    return output


@triton.jit
def _seed_cache(
    source_key, source_value, keys, values, keep, length, tail,
    KB, KH, KT, KD, VB, VH, VT, VD,
    CAPACITY: tl.constexpr, LIVE: tl.constexpr, HEADS: tl.constexpr, WIDTH: tl.constexpr,
    BLOCK_C: tl.constexpr, BLOCK_T: tl.constexpr,
):
    t = tl.program_id(0) * BLOCK_T + tl.arange(0, BLOCK_T)
    i = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
    b = tl.program_id(2)
    slot = (length - tail + t) % CAPACITY
    key_coord = tl.load(keep + i, i < LIVE, other=0)
    k = tl.load(
        source_key + b * KB + (key_coord // WIDTH)[:, None] * KH + t[None, :] * KT + (key_coord % WIDTH)[:, None] * KD,
        (i[:, None] < LIVE) & (t[None, :] < tail), other=0,
    )
    v = tl.load(
        source_value + b * VB + (i // WIDTH)[:, None] * VH + t[None, :] * VT + (i % WIDTH)[:, None] * VD,
        (i[:, None] < HEADS * WIDTH) & (t[None, :] < tail), other=0,
    )
    tl.store(keys + (b * LIVE + i[:, None]) * CAPACITY + slot[None, :], k,
             (i[:, None] < LIVE) & (t[None, :] < tail))
    tl.store(values + (b * HEADS * WIDTH + i[:, None]) * CAPACITY + slot[None, :], v,
             (i[:, None] < HEADS * WIDTH) & (t[None, :] < tail))


def head_major_attention(query, keys, values, starts, coordinates, positions, scale, *, block_t=64, warps=4, skip_empty=False):
    """Attend directly to [B, sum_d, T] keys and [B, KV heads, V dims, T] values."""
    batch, queries, heads, width = query.shape
    k_batch, live, capacity = keys.shape
    kb, kv_heads, vw, vt = values.shape
    if (
        queries != 1 or batch != k_batch or kb != batch or heads % kv_heads or vw != width or vt != capacity
        or not (query.is_contiguous() and keys.is_contiguous() and values.is_contiguous())
    ):
        raise ValueError("Expected contiguous single-token queries and transposed key/value caches")
    splits = triton.cdiv(capacity, block_t)
    shape = (batch, heads, splits)
    partial = torch.empty((*shape, width), device=query.device, dtype=torch.float32)
    maxima = torch.empty(shape, device=query.device, dtype=torch.float32)
    totals = torch.empty_like(maxima)
    output = torch.empty_like(query)
    with torch.cuda.device(query.device):
        _accumulate[(splits, heads, batch)](
            query, keys, values, starts, coordinates, positions, partial, maxima, totals,
            capacity, live, heads, heads // kv_heads, width, splits, scale, block_t,
            triton.next_power_of_2(width), skip_empty, num_warps=warps,
        )
        merge = _merge_tiles[(batch * heads, triton.cdiv(width, 16))]
        launch = (partial, maxima, totals, output, width, splits, triton.next_power_of_2(splits), 16)
        if skip_empty:
            merge(*launch, positions, heads, capacity, block_t, num_warps=4)
        else:
            merge(*launch, num_warps=4)
    return output


@dataclass
class HeadMajorLayer(StaticLayer):
    @property
    def capacity(self):
        return self.keys.shape[-1]

    def seed(self, keys, values, length):
        tail = min(keys.shape[2], self.capacity)
        if tail == 0:
            return
        batch, heads, _, width = keys.shape
        block_c, block_t = 16, 32
        with torch.cuda.device(keys.device):
            _seed_cache[(triton.cdiv(tail, block_t), triton.cdiv(heads * width, block_c), batch)](
                keys[:, :, -tail:], values[:, :, -tail:], self.keys, self.values, self.keep, length, tail,
                *keys.stride(), *values.stride(), self.capacity, self.keep.numel(), heads, width, block_c, block_t,
            )


@triton.jit
def _restore_history(
    keys, values, inverse, key_out, value_out, start, past, total,
    CAPACITY: tl.constexpr, LIVE: tl.constexpr, HEADS: tl.constexpr, WIDTH: tl.constexpr,
    BLOCK_C: tl.constexpr, BLOCK_T: tl.constexpr,
):
    t = tl.program_id(0) * BLOCK_T + tl.arange(0, BLOCK_T)
    c = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
    b = tl.program_id(2)
    slot = (start + t) % CAPACITY
    channel_mask = c < HEADS * WIDTH
    packed = tl.load(inverse + c, channel_mask, other=-1)
    valid = channel_mask[:, None] & (t[None, :] < past)
    k = tl.load(keys + (b * LIVE + packed[:, None]) * CAPACITY + slot[None, :],
                valid & (packed[:, None] >= 0), other=0)
    v = tl.load(values + (b * HEADS * WIDTH + c[:, None]) * CAPACITY + slot[None, :], valid, other=0)
    out = ((b * HEADS + (c // WIDTH)[:, None]) * total + t[None, :]) * WIDTH + (c % WIDTH)[:, None]
    tl.store(key_out + out, k, valid)
    tl.store(value_out + out, v, valid)


class _DirectPrefillLayer(CacheLayerMixin):
    """Expose a dynamic SDPA view of one fixed, transposed cache layer."""

    def __init__(self, state, sliding_window):
        super().__init__()
        self.state = state
        self.sliding_window = sliding_window
        self.is_sliding = sliding_window is not None
        self.cumulative_length = 0
        self.max_batch_size = state.keys.shape[0]
        self.max_cache_len = state.capacity
        width = state.values.shape[1] * state.values.shape[2]
        self.inverse = torch.full((width,), -1, device=state.keep.device, dtype=torch.int32)
        self.inverse[state.keep] = torch.arange(state.keep.numel(), device=state.keep.device, dtype=torch.int32)

    def lazy_initialization(self, key_states, value_states):
        self.device = key_states.device
        self.is_initialized = True

    def get_seq_length(self):
        return self.cumulative_length

    def get_max_cache_shape(self):
        return self.sliding_window if self.is_sliding else -1

    def get_mask_sizes(self, query_length):
        past = self.cumulative_length
        if self.is_sliding:
            past = min(past, self.sliding_window - 1)
        return past + query_length, self.cumulative_length - past

    def update(self, key_states, value_states, *args, **kwargs):
        length = key_states.shape[-2]
        if not self.is_initialized:
            self.lazy_initialization(key_states, value_states)
        total, start = self.get_mask_sizes(length)
        past = total - length
        if past:
            b, h, _, d = key_states.shape
            k = key_states.new_empty((b, h, total, d))
            v = value_states.new_empty((b, h, total, d))
            block_c, block_t = 32, 32
            with torch.cuda.device(key_states.device):
                _restore_history[(triton.cdiv(past, block_t), triton.cdiv(h*d, block_c), b)](
                    self.state.keys, self.state.values, self.inverse, k, v, start, past, total,
                    self.state.capacity, self.state.keep.numel(), h, d, block_c, block_t,
                )
            k[:, :, past:].copy_(key_states)
            v[:, :, past:].copy_(value_states)
        else:
            k, v = key_states.contiguous(), value_states.contiguous()
        self.cumulative_length += length
        self.state.seed(key_states, value_states, self.cumulative_length)
        return k, v


class HeadMajorDecoder(StaticDecoder):
    @torch.inference_mode()
    def __init__(self, model, batch, capacity, *, block_t=64, warps=4, fuse_rotary=True, skip_empty=False):
        super().__init__(model, batch, capacity, packed=True, graph=False)
        self.block_t, self.warps = block_t, warps
        self.fuse_rotary = fuse_rotary
        self.skip_empty = skip_empty
        self.states = [
            HeadMajorLayer(
                state.keys.view(batch, state.keep.numel(), state.capacity),
                state.values.view(batch, *state.values.shape[2:], state.capacity),
                state.keep, state.layout, state.query_inverse, state.key_inverse, state.frequencies,
            )
            for state in self.states
        ]
        self._capture()

    @torch.inference_mode()
    def prefill(self, input_ids, *, chunk_size=512):
        """Run native chunked prefill and write KV directly into the decode ring."""
        if (input_ids.ndim != 2 or input_ids.shape[0] != self.batch or input_ids.device != self.device
                or input_ids.dtype != torch.long or not 0 < input_ids.shape[1] < self.capacity or chunk_size < 1):
            raise ValueError("Expected equal-length CUDA prompts within the decoder capacity")
        self.length = None
        cache = Cache(layers=[
            _DirectPrefillLayer(state, block.self_attn.sliding_window)
            for block, state in zip(self.model.model.layers, self.states, strict=True)
        ])
        with olmo_layer_rope(self.model):
            for part in input_ids.split(chunk_size, dim=1):
                result = self.model(part, past_key_values=cache, use_cache=True, logits_to_keep=1)
        self.length = input_ids.shape[1]
        self.position.fill_(self.length)
        return result.logits

    def _advance(self):
        x = self.model.model.embed_tokens(self.token)
        for block, state in zip(self.model.model.layers, self.states, strict=True):
            attn = block.self_attn
            shape = (self.batch, 1, -1, attn.head_dim)
            q = normalized_projection(x, attn.q_proj, attn.q_norm, state.query_inverse).view(shape)
            k = normalized_projection(x, attn.k_proj, attn.k_norm, state.key_inverse).view(shape)
            v = attn.v_proj(x).view(shape)
            if self.fuse_rotary:
                q = rotate_and_store(q, k, v, state.keys, state.values, state.keep, self.position, state.frequencies)
            else:
                cos, sin = (table[0].index_select(0, self.position)[:, None, :] for table in state.frequencies)
                q, k = apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=2)
                store_head_major_step(k, v, state.keys, state.values, state.keep, self.position)
            out = head_major_attention(
                q, state.keys, state.values, *state.layout, self.position, attn.scaling,
                block_t=self.block_t, warps=self.warps, skip_empty=self.skip_empty,
            )
            x = x + block.post_attention_layernorm(attn.o_proj(out.reshape(self.batch, 1, -1)))
            x = x + block.post_feedforward_layernorm(block.mlp(x))
        self.position.add_(1)
        return self.model.lm_head(self.model.model.norm(x))
