"""Cache exact BF16 prefixes with per-block exponent packing and recurrence admission."""

from collections import OrderedDict
from dataclasses import dataclass

import torch
import triton
import triton.language as tl

from .olmo3_exact_prompt_cache import ExactSlotPromptCache, _Entry


@triton.jit
def _geometry(addresses, capacities, widths, length, slot, WORDS: tl.constexpr):
    segment = tl.program_id(1)
    cap = tl.load(capacities + segment)
    width = tl.load(widths + segment)
    live = tl.minimum(length, cap)
    base = tl.load(addresses + segment).to(tl.pointer_type(tl.uint16))
    return base + slot.to(tl.int64) * width * cap, live, live * width, tl.program_id(0) * WORDS


@triton.jit
def _physical(i, live, cap, PACKED: tl.constexpr):
    return (i // live) * cap + i % live if PACKED else i


@triton.jit(do_not_specialize=["length", "slot"])
def _classify(addresses, capacities, widths, bases, amounts, length, slot,
              PACKED: tl.constexpr, WORDS: tl.constexpr):
    row, live, count, start = _geometry(addresses, capacities, widths, length, slot, WORDS)
    block = tl.program_id(1) * tl.num_programs(0) + tl.program_id(0)
    if start >= count:
        tl.store(bases + block, -2)
        tl.store(amounts + block, 0)
    else:
        i = start + tl.arange(0, WORDS)
        cap = tl.load(capacities + tl.program_id(1))
        bits = tl.load(row + _physical(i, live, cap, PACKED), i < count, other=0).to(tl.int32)
        exp = (bits >> 7) & 255
        low = tl.min(tl.where(exp == 0, 255, exp), 0)
        high = tl.max(exp, 0)
        narrow = high == 0 or high - low <= 14
        tl.store(bases + block, tl.where(narrow, low, -1))
        tl.store(amounts + block, tl.where(narrow, 3 * WORDS // 2, 2 * WORDS))


@triton.jit
def _sign_mantissa(bits):
    return (bits & 127) | ((bits >> 8) & 128)


@triton.jit
def _exponent_code(bits, base):
    e = (bits >> 7) & 255
    return tl.where(e == 0, 15, e - base)


@triton.jit
def _restore_bits(sm, code, base):
    exponent = tl.where(code == 15, 0, code + base)
    return (sm & 127) | (exponent << 7) | ((sm & 128) << 8)


@triton.jit(do_not_specialize=["length", "slot"])
def _move_packed(addresses, capacities, widths, bases, ends, arena, length, slot,
                 PACKED: tl.constexpr, SAVE: tl.constexpr, WORDS: tl.constexpr):
    row, live, count, start = _geometry(addresses, capacities, widths, length, slot, WORDS)
    if start < count:
        block = tl.program_id(1) * tl.num_programs(0) + tl.program_id(0)
        origin = tl.load(ends + block - 1, block > 0, other=0)
        exp_base = tl.load(bases + block).to(tl.int32)
        j = tl.arange(0, WORDS // 2)
        i = start + 2 * j
        cap = tl.load(capacities + tl.program_id(1))
        first = row + _physical(i, live, cap, PACKED)
        second = row + _physical(i + 1, live, cap, PACKED)
        payload = arena + origin
        if exp_base < 0:
            raw = payload.to(tl.pointer_type(tl.uint16))
            if SAVE:
                raw_a = tl.load(first, i < count, other=0)
                raw_b = tl.load(second, i + 1 < count, other=0)
                tl.store(raw + 2 * j, raw_a)
                tl.store(raw + 2 * j + 1, raw_b)
            else:
                tl.store(first, tl.load(raw + 2 * j), i < count)
                tl.store(second, tl.load(raw + 2 * j + 1), i + 1 < count)
        elif SAVE:
            a = tl.load(first, i < count, other=0).to(tl.int32)
            b = tl.load(second, i + 1 < count, other=0).to(tl.int32)
            tl.store(payload + 2 * j, _sign_mantissa(a))
            tl.store(payload + 2 * j + 1, _sign_mantissa(b))
            epochs = _exponent_code(a, exp_base) | (_exponent_code(b, exp_base) << 4)
            tl.store(payload + WORDS + j, epochs)
        else:
            a = tl.load(payload + 2 * j).to(tl.int32)
            b = tl.load(payload + 2 * j + 1).to(tl.int32)
            epochs = tl.load(payload + WORDS + j).to(tl.int32)
            tl.store(first, _restore_bits(a, epochs & 15, exp_base), i < count)
            tl.store(second, _restore_bits(b, epochs >> 4, exp_base), i + 1 < count)


@dataclass
class _PackedEntry:
    arena: torch.Tensor
    bases: torch.Tensor
    ends: torch.Tensor
    logits: torch.Tensor
    tiles: int
    nbytes: int


class LosslessSlotPromptCache(ExactSlotPromptCache):
    """Encode exact BF16 words, choosing storage per prompt under the same byte cap."""

    words = 512

    def _transfer(self, entry, length, slot, *, save):
        if isinstance(entry, _PackedEntry):
            _move_packed[(entry.tiles, len(self.dimensions))](
                self.addresses, self.capacities, self.widths, entry.bases, entry.ends, entry.arena, length, slot,
                self.decoder.packed, save, self.words, num_warps=4,
            )
        else:
            super()._transfer(entry, length, slot, save=save)

    @torch.inference_mode()
    def __call__(self, prompt, slot):
        if prompt in self:
            return super().__call__(prompt, slot)
        length = len(prompt.tokens)
        _validate(self, prompt, slot)
        d = self.decoder
        self.misses += 1
        logits = self.prefill(prompt.ids, slot)
        sizes = [min(length, cap) * width for cap, width in self.dimensions]
        elements = sum(sizes)
        raw_bytes = 2 * elements + 8 * len(sizes) + logits.nbytes
        # The payload needs at least 12 bits per word, even if every block packs.
        if 3 * elements // 2 + logits.nbytes > self.budget_bytes:
            return logits
        tiles = triton.cdiv(max(sizes), self.words)
        bases = torch.empty(tiles * len(sizes), device=d.device, dtype=torch.int16)
        amounts = torch.empty_like(bases, dtype=torch.int32)
        _classify[(tiles, len(sizes))](self.addresses, self.capacities, self.widths, bases, amounts, length, slot,
                                     d.packed, self.words, num_warps=4)
        ends = amounts.cumsum(0, dtype=torch.int64)
        payload = int(ends[-1])
        packed_bytes = payload + bases.nbytes + ends.nbytes + logits.nbytes
        reserved = min(packed_bytes, raw_bytes)
        if reserved > self.budget_bytes:
            return logits
        while self.resident_bytes + reserved > self.budget_bytes:
            _, old = self.entries.popitem(last=False)
            self.resident_bytes -= old.nbytes
            self.evictions += 1
            del old
        if packed_bytes < raw_bytes:
            entry = _PackedEntry(torch.empty(payload, device=d.device, dtype=torch.uint8),
                                 bases, ends, logits.clone(), tiles, reserved)
        else:
            offsets, offset = [], 0
            for size in sizes:
                offsets.append(offset)
                offset += size
            entry = _Entry(torch.empty(elements, device=d.device, dtype=torch.bfloat16),
                           torch.tensor(offsets, device=d.device, dtype=torch.long), logits.clone(),
                           triton.cdiv(max(sizes), 512), reserved)
        self._transfer(entry, length, slot, save=True)
        self.entries[prompt.tokens] = entry
        self.resident_bytes += reserved
        self.high_water_bytes = max(self.high_water_bytes, self.resident_bytes)
        return logits


def _validate(cache, prompt, slot):
    decoder, ids = cache.decoder, prompt.ids
    length = len(prompt.tokens)
    if (ids.shape != (1, length) or not 0 < length < decoder.capacity or ids.dtype != torch.long
            or ids.device != decoder.device or not 0 <= slot < decoder.batch
            or torch.cuda.current_stream(decoder.device) != cache.stream):
        raise ValueError("Use a bound unpadded prompt, a free decode slot and the original stream")


class RecurringSlotPrompts:
    """Admit configured history or a prompt seen at least twice; bound host history."""

    def __init__(self, cache, history_limit=256):
        if history_limit < 1:
            raise ValueError("The recurrence history must store at least one key")
        self.cache = cache
        self.history_limit = history_limit
        self.history = OrderedDict()
        self.bypasses = 0

    def __contains__(self, prompt):
        return prompt in self.cache

    @torch.inference_mode()
    def __call__(self, prompt, slot, *, historical=False):
        _validate(self.cache, prompt, slot)
        key = prompt.tokens
        recurring = historical or key in self.history or prompt in self.cache
        self.history[key] = None
        self.history.move_to_end(key)
        if len(self.history) > self.history_limit:
            self.history.popitem(last=False)
        if recurring:
            return self.cache(prompt, slot)
        self.bypasses += 1
        return self.cache.prefill(prompt.ids, slot)
