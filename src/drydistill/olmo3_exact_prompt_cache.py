"""Retain exact full-prompt KV and initial logits under a fixed device byte budget."""

from collections import OrderedDict
from dataclasses import dataclass

import torch
import triton
import triton.language as tl


@dataclass(frozen=True)
class Prompt:
    """Keep a read-only device input bound to its exact host token sequence."""

    tokens: tuple[int, ...]
    ids: torch.Tensor

    @classmethod
    def upload(cls, tokens, device):
        tokens = tuple(tokens)
        return cls(tokens, torch.tensor([tokens], device=device, dtype=torch.long))


@triton.jit(do_not_specialize=["length", "slot"])
def _transfer(addresses, capacities, widths, offsets, arena, length, slot,
              PACKED: tl.constexpr, SAVE: tl.constexpr, BLOCK: tl.constexpr):
    seg = tl.program_id(1)
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    cap = tl.load(capacities + seg)
    width = tl.load(widths + seg)
    offset = tl.load(offsets + seg)
    live = tl.minimum(length, cap)
    base = tl.load(addresses + seg).to(tl.pointer_type(tl.bfloat16))
    physical = (i // live) * cap + i % live if PACKED else i
    ring = base + slot * width * cap + physical
    active = i < live * width
    if SAVE:
        value = tl.load(ring, active, other=0)
        tl.store(arena + offset + i, value, active)
    else:
        value = tl.load(arena + offset + i, active, other=0)
        tl.store(ring, value, active)


@dataclass
class _Entry:
    arena: torch.Tensor
    offsets: torch.Tensor
    logits: torch.Tensor
    tiles: int
    nbytes: int


class ExactSlotPromptCache:
    """Reuse full prompts for one fixed model, ring layout and serial CUDA stream.

    Active decode rows are owned by the caller. Cache entries hold copies of
    the valid physical prefix, with the whole physical row for wrapped rings.
    The bound covers retained KV, logits and each entry's device offsets.
    """

    @torch.inference_mode()
    def __init__(self, decoder, prefill, budget_bytes):
        if budget_bytes < 0:
            raise ValueError("The prompt cache budget must be nonnegative")
        self.decoder, self.prefill = decoder, prefill
        self.budget_bytes = budget_bytes
        self.stream = torch.cuda.current_stream(decoder.device)
        self.entries = OrderedDict()
        self.resident_bytes = self.high_water_bytes = 0
        self.hits = self.misses = self.evictions = 0

        tensors = [(state.capacity, value) for state in decoder.states for value in (state.keys, state.values)]
        if not tensors or any(not value.is_contiguous() or value.dtype != torch.bfloat16
                              or value.device != decoder.device or value.shape[0] != decoder.batch
                              for _, value in tensors):
            raise ValueError("Exact prefill caching requires the original contiguous BF16 decode rings")
        self.dimensions = tuple((cap, v.numel() // (cap * decoder.batch)) for cap, v in tensors)
        self.addresses = torch.tensor([v.data_ptr() for _, v in tensors], device=decoder.device, dtype=torch.long)
        self.capacities = torch.tensor([x[0] for x in self.dimensions], device=decoder.device, dtype=torch.int32)
        self.widths = torch.tensor([x[1] for x in self.dimensions], device=decoder.device, dtype=torch.int32)

    def __contains__(self, prompt):
        return prompt.tokens in self.entries

    def _transfer(self, entry, length, slot, *, save):
        block = 512
        _transfer[(entry.tiles, len(self.dimensions))](
            self.addresses, self.capacities, self.widths, entry.offsets, entry.arena, length, slot,
            self.decoder.packed, save, block, num_warps=4,
        )

    @torch.inference_mode()
    def __call__(self, prompt, slot):
        d = self.decoder
        ids = prompt.ids
        length = len(prompt.tokens)
        if (ids.shape != (1, length) or not 0 < length < d.capacity or ids.dtype != torch.long
                or ids.device != d.device or not 0 <= slot < d.batch or torch.cuda.current_stream(d.device) != self.stream):
            raise ValueError("Use a bound unpadded prompt, a free slot and the original CUDA stream")
        key = prompt.tokens
        entry = self.entries.get(key)
        if entry is not None:
            self.entries.move_to_end(key)
            self._transfer(entry, length, slot, save=False)
            self.hits += 1
            return entry.logits

        self.misses += 1
        logits = self.prefill(ids, slot)
        sizes = [min(length, cap) * width for cap, width in self.dimensions]
        elements = sum(sizes)
        nbytes = 2 * elements + 8 * len(sizes) + logits.nbytes
        if nbytes > self.budget_bytes:
            return logits

        while self.resident_bytes + nbytes > self.budget_bytes:
            _, old = self.entries.popitem(last=False)
            self.resident_bytes -= old.nbytes
            self.evictions += 1
            del old
        offsets, offset = [], 0
        for size in sizes:
            offsets.append(offset)
            offset += size
        entry = _Entry(torch.empty(elements, device=d.device, dtype=torch.bfloat16),
                       torch.tensor(offsets, device=d.device, dtype=torch.long), logits.clone(),
                       triton.cdiv(max(sizes), 512), nbytes)
        self._transfer(entry, length, slot, save=True)
        self.entries[key] = entry
        self.resident_bytes += nbytes
        self.high_water_bytes = max(self.high_water_bytes, self.resident_bytes)
        return logits
