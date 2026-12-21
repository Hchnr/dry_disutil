"""Losslessly encode derived BF16 decode embeddings without new learned tensors."""

import torch
from torch import nn
import triton
import triton.language as tl

from .qwen_input_complement import WIDTH

BLOCK = 256


@triton.jit
def _decode_rows(ids, logical, exact, payload, exp_diff, bases, offsets, outliers,
                 patches, patch_columns, patch_offsets, out, physical: tl.constexpr,
                 width: tl.constexpr, block: tl.constexpr, batch: tl.constexpr, tail_count: tl.constexpr):
    batch_row, group = tl.program_id(0), tl.program_id(1)
    token = tl.load(ids + batch_row)
    row = tl.load(logical + token).to(tl.int32)
    columns = group * block + tl.arange(0, block)
    if row < physical:
        values = tl.load(exact + row * width + columns)
    else:
        tail = row - physical
        index = tail * width + columns
        metadata = tail * (width // block) + group
        m = tl.load(payload + index).to(tl.uint16)
        packed = tl.load(exp_diff + index // 2).to(tl.uint32)
        diff = (packed >> ((index % 2) * 4)) & 15
        escape = diff == 15
        rank = tl.cumsum(escape.to(tl.int32), axis=0)
        ref = tl.load(bases + metadata).to(tl.int32)
        start = tl.load(offsets + metadata).to(tl.int32)
        external = tl.load(outliers + start + rank - 1, mask=escape, other=0).to(tl.int32)
        exponent = tl.where(escape, external, ref - diff.to(tl.int32)).to(tl.uint16)
        bits = ((m & 128) << 8) | (exponent << 7) | (m & 127)
        if batch == 2:
            other = tl.load(logical + tl.load(ids + 1 - batch_row))
            if other >= physical:
                key = batch_row * tail_count + tail
                begin = tl.load(patch_offsets + key)
                end = tl.load(patch_offsets + key + 1)
                for k in range(begin, end):
                    column = tl.load(patch_columns + k)
                    value = tl.load(patches + k).to(tl.uint16)
                    bits = tl.where(columns == column, value, bits)
        values = bits.to(tl.bfloat16, bitcast=True)
    tl.store(out + batch_row * width + columns, values)


def encode(rows):
    if rows.ndim != 2 or rows.shape[1] != WIDTH or rows.dtype != torch.bfloat16 or not rows.is_cuda:
        raise ValueError("The cache codec requires CUDA BF16 rows with the native compact width")
    raw = rows.contiguous().view(torch.int16).to(torch.int32) & 65535
    exponent = (raw >> 7) & 255
    tiles = exponent.view(-1, BLOCK)
    base = tiles.amax(dim=1)
    diff = base[:, None] - tiles
    escape = diff >= 15
    encoded = diff.clamp_max(15).to(torch.int32).reshape(-1, 2)
    packed = (encoded[:, 0] | (encoded[:, 1] << 4)).to(torch.uint8)
    count = escape.sum(dim=1, dtype=torch.int32)
    offsets = count.cumsum(0, dtype=torch.int32) - count
    payload = ((raw & 127) | ((raw >> 8) & 128)).to(torch.uint8).flatten()
    return (payload, packed, base.to(torch.uint8), offsets, tiles[escape].to(torch.uint8))


def position_deltas(rows, two_low):
    changes = []
    for placement in two_low:
        if placement.shape != rows.shape or placement.dtype != rows.dtype or placement.device != rows.device:
            raise ValueError("The two-row replay shape differs from the singleton reference")
        changed = placement.view(torch.int16) != rows.view(torch.int16)
        row, column = changed.nonzero(as_tuple=True)
        changes.append((placement.view(torch.int16)[row, column], column.to(torch.int16),
                        changed.sum(1, dtype=torch.int32)))
    if len(changes) != 2:
        raise ValueError("Both positions of the two-row correction need independent evidence")
    bits, columns, sizes = [torch.cat(pieces) for pieces in zip(*changes, strict=True)]
    offsets = torch.cat((sizes.new_zeros(1), sizes.cumsum(0, dtype=torch.int32)))
    return bits, columns, offsets


class CachedDecodeInput(nn.Module):
    """Optional fixed B1/B2 lookup; leave prefill and unsupported shapes on the existing path."""

    def __init__(self, fallback, corrected_rows, two_low):
        super().__init__()
        self.fallback = fallback
        self.physical = len(fallback.original.weight)
        self.tail_count = len(fallback.original.coefficients)
        self.device_index = corrected_rows.device.index
        if len(corrected_rows) != self.tail_count or corrected_rows.device != self.weight.device:
            raise ValueError("The cache does not cover the resident physical tail")
        names = ("payload", "exponent_diff", "bases", "offsets", "outliers")
        for name, contents in zip(names, encode(corrected_rows), strict=True):
            self.register_buffer(name, contents, persistent=False)
        for name, contents in zip(("patches", "patch_columns", "patch_offsets"),
                                  position_deltas(corrected_rows, two_low), strict=True):
            self.register_buffer(name, contents, persistent=False)

    @property
    def weight(self):
        return self.fallback.weight

    def cached_bytes(self):
        return sum(x.numel() * x.element_size() for x in (
            self.payload, self.exponent_diff, self.bases, self.offsets, self.outliers,
            self.patches, self.patch_columns, self.patch_offsets))

    def forward(self, ids):
        if (ids.ndim != 2 or ids.shape[1] != 1 or ids.shape[0] not in (1, 2)
                or not ids.is_cuda or ids.device != self.weight.device or ids.device.index != self.device_index
                or self.training):
            return self.fallback(ids)
        out = torch.empty((ids.shape[0], 1, WIDTH), device=ids.device, dtype=torch.bfloat16)
        _decode_rows[(ids.shape[0], WIDTH // BLOCK)](
            ids.contiguous(), self.fallback.original.logical_rows, self.weight, self.payload, self.exponent_diff,
            self.bases, self.offsets, self.outliers, self.patches, self.patch_columns, self.patch_offsets,
            out, self.physical, WIDTH, BLOCK, ids.shape[0], self.tail_count, num_warps=4)
        return out
