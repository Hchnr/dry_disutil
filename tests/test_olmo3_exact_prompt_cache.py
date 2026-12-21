from types import SimpleNamespace

import pytest
import torch

from drydistill.olmo3_exact_prompt_cache import ExactSlotPromptCache, Prompt


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA ring storage")
@pytest.mark.parametrize("packed", (False, True))
@torch.inference_mode()
def test_full_prompt_cache_replays_wrapped_bits_and_does_not_hit_equally_long_prompt(packed):
    device = torch.device("cuda", torch.cuda.current_device())
    states = []
    for cap, channels in ((8, 5), (17, 3)):
        key_shape = (3, channels, cap) if packed else (3, cap, channels)
        val_shape = (3, 2, 4, cap) if packed else (3, cap, 2, 4)
        keys, values = (torch.zeros(shape, device=device, dtype=torch.bfloat16) for shape in (key_shape, val_shape))
        states.append(SimpleNamespace(keys=keys, values=values, capacity=cap))
    decoder = SimpleNamespace(device=device, batch=3, capacity=17, packed=packed, states=states)

    def fresh(ids, slot):
        n, token = ids.shape[1], int(ids[0, 0])
        for state in states:
            tail = min(n, state.capacity)
            for raw in (state.keys, state.values):
                view = raw[slot, ..., :tail] if packed else raw[slot, :tail]
                view.copy_(torch.arange(view.numel(), device=device).reshape(view.shape) + token)
        return torch.arange(token, token + 6, device=device, dtype=torch.bfloat16)[None]

    cache = ExactSlotPromptCache(decoder, fresh, budget_bytes=550)
    original = Prompt.upload(range(13), device)
    same_length = Prompt.upload(range(1, 14), device)
    rejected = Prompt.upload(range(16), device)
    output = cache(original, 0)
    native = [(state.keys[0].clone(), state.values[0].clone()) for state in states]
    for state in states:
        state.keys.fill_(-4)
        state.values.fill_(-4)
    assert output.equal(cache(original, 2))
    for state, saved in zip(states, native, strict=True):
        tail = min(13, state.capacity)
        for actual, ref in zip((state.keys, state.values), saved, strict=True):
            if packed:
                assert actual[2, ..., :tail].equal(ref[..., :tail])
                assert actual[2, ..., tail:].eq(-4).all()
            else:
                assert actual[2, :tail].equal(ref[:tail])
                assert actual[2, tail:].eq(-4).all()
            assert actual[:2].eq(-4).all()
    assert not output.equal(cache(same_length, 1))
    assert same_length in cache and original not in cache
    cache(rejected, 0)
    assert rejected not in cache and same_length in cache
    assert (cache.hits, cache.misses, cache.evictions) == (1, 3, 1)
    assert cache.high_water_bytes == cache.resident_bytes <= cache.budget_bytes
