from types import SimpleNamespace

import pytest
import torch

from drydistill.olmo3_exact_prompt_cache import ExactSlotPromptCache, Prompt
from drydistill.olmo3_lossless_prompt_cache import LosslessSlotPromptCache, RecurringSlotPrompts, _PackedEntry


def fixture(packed):
    device = torch.device("cuda", torch.cuda.current_device())
    shapes = ((2, 176, 28), (2, 209, 64)) if packed else ((2, 28, 176), (2, 64, 209))
    states = [SimpleNamespace(keys=torch.empty(s, device=device, dtype=torch.bfloat16),
                              values=torch.empty(s, device=device, dtype=torch.bfloat16), capacity=cap)
              for s, cap in zip(shapes, (28, 64), strict=True)]
    decoder = SimpleNamespace(states=states, device=device, batch=2, capacity=64, packed=packed)

    def native(ids, slot):
        n = ids.shape[1]
        for r, layer in enumerate(states):
            live = min(n, layer.capacity)
            for kind, storage in enumerate((layer.keys, layer.values)):
                view = storage[slot, :, :live] if packed else storage[slot, :live]
                i = torch.arange(view.numel(), device=device, dtype=torch.int32)
                bits = ((i % 3) << 15) | ((i % 8 + 120 + kind + r) << 7) | (i % 127)
                bits[:6] = torch.tensor([0, 0x8000, 13, 0x7F81, 0xFF80, 0x7FC1], device=device)
                view.copy_(bits.to(torch.int16).view(torch.bfloat16).reshape(view.shape))
        return ids[:, :8].to(torch.bfloat16)

    return decoder, native, device


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires a CUDA device")
@pytest.mark.parametrize("packed", (False, True))
@torch.inference_mode()
def test_lossless_cache_replays_signed_zero_nan_and_mixed_raw_blocks(packed):
    d, native, device = fixture(packed)
    cache = LosslessSlotPromptCache(d, native, 128 * 1024)
    prompt = Prompt.upload(range(45), device)
    expected = cache(prompt, 0).clone()
    entry = cache.entries[prompt.tokens]
    assert isinstance(entry, _PackedEntry)
    assert (entry.bases == -1).any()
    assert (entry.bases >= 0).any()
    assert cache.resident_bytes < 2 * sum(min(45, s.capacity) * v[0].numel() // s.capacity
                                         for s in d.states for v in (s.keys, s.values))
    key_values = [tuple(v[0].clone() for v in (s.keys, s.values)) for s in d.states]
    for state in d.states:
        state.keys.fill_(-4)
        state.values.fill_(-4)
    assert cache(prompt, 1).equal(expected)
    for state, pair in zip(d.states, key_values, strict=True):
        for live, ref in zip((state.keys[1], state.values[1]), pair, strict=True):
            tail = min(len(prompt.tokens), state.capacity)
            a, b = (live[:, :tail], ref[:, :tail]) if packed else (live[:tail], ref[:tail])
            assert a.contiguous().view(torch.int16).equal(b.contiguous().view(torch.int16))
            remaining = live[:, tail:] if packed else live[tail:]
            assert remaining.eq(-4).all()
        assert state.keys[0].eq(-4).all() and state.values[0].eq(-4).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires a CUDA device")
@torch.inference_mode()
def test_recurrence_gate_does_not_write_first_appearance_and_bounds_history():
    d, native, device = fixture(False)
    raw = ExactSlotPromptCache(d, native, 128 * 1024)
    cache = RecurringSlotPrompts(raw, history_limit=2)
    a, b, c = [Prompt.upload(range(i, i + 24), device) for i in range(3)]
    cache(a, 0)
    cache(b, 0)
    assert cache.bypasses == 2 and not raw.entries
    cache(a, 0)
    assert a in cache and cache.bypasses == 2
    cache(c, 0)
    assert len(cache.history) == 2 and b.tokens not in cache.history
    cache(b, 1)
    assert cache.bypasses == 4 and b not in cache
    assert cache(a, 1).equal(a.ids[:, :8].to(torch.bfloat16))
    assert raw.hits == 1
