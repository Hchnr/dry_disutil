from contextlib import nullcontext

import pytest
import torch
from transformers import Olmo3Config, Olmo3ForCausalLM

from drydistill.head_major_decode import HeadMajorDecoder
from drydistill.olmo3_slot_prefill_pool import SlotPrefillGraphPool
from drydistill.static_packed_decode import StaticDecoder


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA graph support")
@pytest.mark.parametrize("packed", [False, True])
@torch.inference_mode()
def test_prefill_pool_preserves_other_slots_across_arbitrary_replay(packed):
    config = Olmo3Config(
        vocab_size=64, hidden_size=128, intermediate_size=192, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, sliding_window=17,
        layer_types=["sliding_attention", "full_attention"], max_position_embeddings=64,
    )
    config._attn_implementation = "sdpa"
    model = Olmo3ForCausalLM(config).to(device="cuda", dtype=torch.bfloat16).eval()
    for block in model.model.layers:
        block.self_attn.k_norm.weight[[3, 19, 45, 61]] = 0
    decoder = (HeadMajorDecoder(model, batch=3, capacity=37) if packed
               else StaticDecoder(model, batch=3, capacity=37, packed=False, graph=False))
    prompts = {n: torch.arange(n, device="cuda")[None] for n in (9, 25)}
    missing = []

    def fallback(ids, slot):
        missing.append((ids.shape[1], slot))
        return model(ids, logits_to_keep=1).logits[:, -1]

    graph = SlotPrefillGraphPool(decoder, prompts, nullcontext, fallback)
    assert {s.graph.pool() for s in graph.entries.values()} == {graph.pool}
    retained = {}
    for length, slot, offset in ((9, 2, 0), (25, 0, 2), (9, 1, 3), (25, 1, 1), (9, 0, 2)):
        ids = prompts[length] + offset
        ref = model(ids, use_cache=True, logits_to_keep=1)
        out = graph(ids, slot)
        retained[slot] = out, ref.logits[:, -1]
        for observed, expected in retained.values():
            assert observed.view(torch.int16).equal(expected.view(torch.int16))
        for state, layer in zip(decoder.states, ref.past_key_values.layers, strict=True):
            past = layer.keys.shape[2]
            where = torch.arange(length - past, length, device="cuda") % state.capacity
            keys = layer.keys[0].transpose(0, 1).flatten(1).index_select(1, state.keep)
            values = layer.values[0].transpose(0, 1)
            if packed:
                actual_k = state.keys[slot].index_select(-1, where).T
                actual_v = state.values[slot].index_select(-1, where).permute(2, 0, 1)
            else:
                actual_k = state.keys[slot].index_select(0, where)
                actual_v = state.values[slot].index_select(0, where)
            assert actual_k.contiguous().view(torch.int16).equal(keys.contiguous().view(torch.int16))
            assert actual_v.contiguous().view(torch.int16).equal(values.contiguous().view(torch.int16))
    unknown = torch.arange(12, device="cuda")[None]
    assert graph(unknown, 2).equal(model(unknown, logits_to_keep=1).logits[:, -1])
    assert missing == [(12, 2)]
    assert set(graph.entries) == {9, 25}
    torch.cuda.synchronize()
