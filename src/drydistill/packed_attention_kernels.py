"""CUDA split reductions for decoding directly over variable-width key heads."""

import torch
import triton
import triton.language as tl


@triton.jit
def _normalize_rows(
    thin, gain, inverse, diagonal_energy, output, ACTIVE: tl.constexpr, N: tl.constexpr,
    WIDTH: tl.constexpr, DIAGONAL: tl.constexpr, EPS: tl.constexpr, BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    dim = tl.arange(0, BLOCK)
    v = tl.load(thin + row * N + dim, dim < N, other=0).to(tl.float32)
    active = tl.sum(tl.where(dim < ACTIVE, v * v, 0.0), 0)
    energy = tl.sum(tl.where(dim >= ACTIVE, v * v, 0.0), 0)
    if DIAGONAL:
        energy += tl.load(diagonal_energy + row)
    shadow = tl.sqrt(energy).to(thin.dtype.element_ty).to(tl.float32)
    inv_rms = tl.rsqrt((active + shadow * shadow) / WIDTH + EPS)
    idx = tl.load(inverse + dim, dim < WIDTH, other=-1)
    x = tl.load(thin + row * N + idx, idx >= 0, other=0).to(tl.float32)
    g = tl.load(gain + dim, dim < WIDTH, other=0).to(tl.float32)
    tl.store(output + row * WIDTH + dim, (x * inv_rms) * g, dim < WIDTH)


def compact_rms(thin, gain, inverse, active, eps, diagonal_energy=None):
    """Fuse restoration of live coordinates and the original projection RMS."""
    rows = thin.numel() // thin.shape[-1]
    output = torch.empty((*thin.shape[:-1], gain.numel()), dtype=thin.dtype, device=thin.device)
    with torch.cuda.device(thin.device):
        _normalize_rows[(rows,)](
            thin, gain, inverse, thin if diagonal_energy is None else diagonal_energy, output,
            active, thin.shape[-1], gain.numel(), diagonal_energy is not None,
            eps, triton.next_power_of_2(max(thin.shape[-1], gain.numel())), num_warps=4,
        )
    return output


@triton.jit(do_not_specialize=["tokens", "QB", "QH", "KB", "KT", "VB", "VH", "VT", "MB"])
def _decode_tiles(
    query, keys, values, starts, coordinates, mask, lengths, partial, maxima, totals, tokens,
    QB, QH, QD: tl.constexpr,
    KB, KT, KD: tl.constexpr,
    VB, VH, VT, VD: tl.constexpr,
    MB, MT: tl.constexpr, MASK: tl.constexpr,
    USE_LENGTHS: tl.constexpr,
    HEADS: tl.constexpr, GROUP: tl.constexpr, WIDTH: tl.constexpr,
    SPLITS: tl.constexpr, SCALE: tl.constexpr,
    BLOCK_T: tl.constexpr, BLOCK_D: tl.constexpr, BLOCKS: tl.constexpr,
):
    seq_block = tl.program_id(0)
    head = tl.program_id(1)
    batch = tl.program_id(2)
    kv_head = head // GROUP
    left = tl.load(starts + kv_head)
    right = tl.load(starts + kv_head + 1)
    dim = tl.arange(0, BLOCK_D)
    key_dim = dim < right - left
    value_dim = dim < WIDTH
    coord = tl.load(coordinates + kv_head * WIDTH + dim, dim < WIDTH, other=0)
    q = tl.load(query + batch * QB + head * QH + coord * QD, key_dim, other=0).to(tl.float32)
    value_base = values + batch * VB + kv_head * VH
    key_base = keys + batch * KB + left * KD
    maximum = tl.full((), -float("inf"), tl.float32)
    total = tl.full((), 0.0, tl.float32)
    output = tl.full((BLOCK_D,), 0.0, tl.float32)
    limit = tokens
    blocks = BLOCKS
    if USE_LENGTHS:
        limit = tl.load(lengths + batch)
        live = tl.maximum(0, limit - seq_block * BLOCKS * BLOCK_T)
        blocks = tl.minimum(BLOCKS, tl.cdiv(live, BLOCK_T))
    for block in range(blocks):
        t = (seq_block * BLOCKS + block) * BLOCK_T + tl.arange(0, BLOCK_T)
        valid = t < limit
        k = tl.load(key_base + t[:, None] * KT + dim[None, :] * KD, valid[:, None] & key_dim[None, :], other=0)
        scores = tl.sum(k.to(tl.float32) * q[None, :], 1) * SCALE
        if MASK == 1:
            valid = valid & tl.load(mask + batch * MB + t * MT, valid, other=0)
        elif MASK == 2:
            scores += tl.load(mask + batch * MB + t * MT, valid, other=0).to(tl.float32)
        scores = tl.where(valid, scores, -float("inf"))
        new_max = tl.maximum(maximum, tl.max(scores, 0))
        center = tl.where(new_max == -float("inf"), 0.0, new_max)
        previous = tl.exp(maximum - center)
        probabilities = tl.exp(scores - center)
        v = tl.load(value_base + t[:, None] * VT + dim[None, :] * VD, valid[:, None] & value_dim[None, :], other=0)
        output = previous * output + tl.sum(probabilities[:, None] * v.to(tl.float32), 0)
        total = previous * total + tl.sum(probabilities, 0)
        maximum = new_max

    slot = (batch * HEADS + head) * SPLITS + seq_block
    tl.store(partial + slot * WIDTH + dim, output, value_dim)
    tl.store(maxima + slot, maximum)
    tl.store(totals + slot, total)


@triton.jit
def _merge_tiles(
    partial, maxima, totals, result, WIDTH: tl.constexpr, SPLITS: tl.constexpr,
    BLOCK_S: tl.constexpr, BLOCK_D: tl.constexpr, positions=None,
    HEADS: tl.constexpr = 0, CAPACITY: tl.constexpr = 0, BLOCK_T: tl.constexpr = 0,
):
    slot = tl.program_id(0)
    dim = tl.program_id(1) * BLOCK_D + tl.arange(0, BLOCK_D)
    split = tl.arange(0, BLOCK_S)
    start = slot * SPLITS
    if HEADS:
        length = tl.minimum(tl.load(positions + slot // HEADS) + 1, CAPACITY)
        limit = tl.cdiv(length, BLOCK_T)
    else:
        limit = SPLITS
    maxima = tl.load(maxima + start + split, split < limit, other=-float("inf"))
    high = tl.max(maxima, 0)
    weights = tl.exp(maxima - tl.where(high == -float("inf"), 0.0, high))
    totals = tl.load(totals + start + split, split < limit, other=0)
    denom = tl.sum(weights * totals, 0)
    out = tl.load(
        partial + (start + split[:, None]) * WIDTH + dim[None, :],
        (split[:, None] < limit) & (dim[None, :] < WIDTH),
        other=0,
    )
    out = tl.sum(out * weights[:, None], 0)
    tl.store(result + slot * WIDTH + dim, tl.where(denom > 0, out / denom, 0), dim < WIDTH)


def packed_decode(query, keys, values, starts, coordinates, scale, mask=None, lengths=None):
    """Return [batch, heads, 1, width] for one query over a packed key cache."""
    batches, heads, queries, width = query.shape
    kv_heads = values.shape[1]
    tokens = keys.shape[2]
    if queries != 1 or not tokens or heads % kv_heads:
        raise ValueError("Expected a single query with compatible key/value heads")
    if keys.shape[:3] != (batches, 1, tokens) or values.shape != (batches, kv_heads, tokens, width):
        raise ValueError("Unexpected key or value cache shape")
    if lengths is not None and (lengths.shape != (batches,) or not lengths.is_contiguous()):
        raise ValueError("Expected one contiguous key length per batch row")
    if mask is None:
        mask_kind, mask_b, mask_t = 0, 0, 0
        mask = query  # unused pointer
    else:
        if mask.ndim != 4 or mask.shape[0] not in (1, batches) or mask.shape[1:] != (1, 1, tokens):
            raise ValueError("Expected a shared-head decoding mask")
        mask_kind = 1 if mask.dtype == torch.bool else 2
        mask_b = mask.stride(0) if mask.shape[0] == batches and batches > 1 else 0
        mask_t = mask.stride(3)

    block_t, blocks = 32, 4
    splits = triton.cdiv(tokens, block_t * blocks)
    shape = (batches, heads, splits)
    partial = torch.empty((*shape, width), dtype=torch.float32, device=query.device)
    maxima = torch.empty(shape, dtype=torch.float32, device=query.device)
    totals = torch.empty_like(maxima)
    result = torch.empty((batches, heads, 1, width), dtype=query.dtype, device=query.device)
    with torch.cuda.device(query.device):
        _decode_tiles[(splits, heads, batches)](
            query, keys, values, starts, coordinates, mask, query if lengths is None else lengths,
            partial, maxima, totals, tokens,
            query.stride(0), query.stride(1), query.stride(3),
            keys.stride(0), keys.stride(2), keys.stride(3),
            *values.stride(),
            mask_b, mask_t, mask_kind, lengths is not None, heads, heads // kv_heads, width, splits, scale,
            block_t, triton.next_power_of_2(width), blocks,
            num_warps=4,
        )
        _merge_tiles[(batches * heads, triton.cdiv(width, 16))](
            partial, maxima, totals, result, width, splits, triton.next_power_of_2(splits), 16, num_warps=4,
        )
    return result


@triton.jit
def _write_step(
    key, value, key_cache, value_cache, keep, positions,
    CAPACITY: tl.constexpr, WIDTH: tl.constexpr, LIVE: tl.constexpr, BLOCK: tl.constexpr,
):
    batch = tl.program_id(1)
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    position = tl.load(positions + batch) % CAPACITY
    row = batch * CAPACITY + position
    source = tl.load(keep + i, i < LIVE, other=0)
    k = tl.load(key + batch * WIDTH + source, i < LIVE, other=0)
    v = tl.load(value + batch * WIDTH + i, i < WIDTH, other=0)
    tl.store(key_cache + row * LIVE + i, k, i < LIVE)
    tl.store(value_cache + row * WIDTH + i, v, i < WIDTH)


def store_static_step(key, value, key_cache, value_cache, keep, positions):
    """Write a new token directly into preallocated fixed or sliding slots."""
    batches, capacity, live = key_cache.shape
    width = value_cache.shape[-2] * value_cache.shape[-1]
    block = 256
    with torch.cuda.device(key.device):
        _write_step[(triton.cdiv(max(live, width), block), batches)](
            key, value, key_cache, value_cache, keep, positions, capacity, width, live, block,
        )
