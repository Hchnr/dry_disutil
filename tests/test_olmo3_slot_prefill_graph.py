from contextlib import nullcontext

import pytest
import torch
from transformers import Olmo3Config, Olmo3ForCausalLM

from drydistill.head_major_decode import HeadMajorDecoder
from drydistill.olmo3_slot_prefill_graph import SlotPrefillGraph
from drydistill.static_packed_decode import StaticDecoder


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA graph support")
@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("tokens", [9, 25])
@torch.inference_mode()
def test_prefill_graph_writes_only_requested_slot_and_preserves_wrapped_kv(packed, tokens):
    config = Olmo3Config(
        vocab_size=64, hidden_size=128, intermediate_size=192, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, sliding_window=17,
        layer_types=["sliding_attention", "full_attention"], max_position_embeddings=64,
    )
    config._attn_implementation = "sdpa"
    model = Olmo3ForCausalLM(config).to(device="cuda", dtype=torch.bfloat16).eval()
    for layer in model.model.layers:
        layer.self_attn.k_norm.weight[[3, 19, 45, 61]] = 0
    decoder = (HeadMajorDecoder(model, batch=3, capacity=37) if packed
               else StaticDecoder(model, batch=3, capacity=37, packed=False, graph=False))
    ids = torch.arange(tokens, device="cuda").unsqueeze(0)
    graph = SlotPrefillGraph(decoder, ids, nullcontext)
    assert graph.masks["full_attention"] is None
    assert (graph.masks["sliding_attention"] is None) == (tokens < config.sliding_window)
    for state in decoder.states:
        state.keys.fill_(0.5)
        state.values.fill_(0.5)
    for slot, prompt in ((2, ids.flip(1).contiguous()), (1, ids)):
        ref = model(prompt, use_cache=True, logits_to_keep=1)
        actual = graph(prompt, slot)
        assert actual.contiguous().view(torch.int16).equal(ref.logits[:, -1].contiguous().view(torch.int16))
        for state, layer in zip(decoder.states, ref.past_key_values.layers, strict=True):
            past = layer.keys.shape[2]
            where = torch.arange(tokens - past, tokens, device="cuda") % state.capacity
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
            assert state.keys[0].eq(0.5).all() and state.values[0].eq(0.5).all()
