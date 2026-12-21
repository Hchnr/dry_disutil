import pytest
import torch
from transformers import Olmo3Config, Olmo3ForCausalLM
from transformers.models.olmo3.modeling_olmo3 import apply_rotary_pos_emb

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")


def test_skipping_empty_tiles_is_bitwise_exact_for_mixed_rows():
    pytest.importorskip("triton")
    from drydistill.head_major_decode import head_major_attention
    from drydistill.packed_decode import key_layout

    opts = {"device": "cuda", "dtype": torch.bfloat16}
    generator = torch.Generator(device="cuda").manual_seed(53)
    batch, heads, kv_heads, width, capacity = 4, 8, 4, 128, 193
    keep = torch.tensor([1, *range(128, 160), *range(256, 384)], device="cuda")
    layout = key_layout(keep, kv_heads, width)
    query = torch.randn((batch, 1, heads, width), generator=generator, **opts)
    keys = torch.randn((batch, keep.numel(), capacity), generator=generator, **opts)
    values = torch.randn((batch, kv_heads, width, capacity), generator=generator, **opts)
    for positions in ([0, 63, 64, 208], [89, 32, 384, 191]):
        positions = torch.tensor(positions, device="cuda", dtype=torch.int32)
        reference = head_major_attention(query, keys, values, *layout, positions, width ** -0.5)
        actual = head_major_attention(query, keys, values, *layout, positions, width ** -0.5, skip_empty=True)
        assert actual.view(torch.uint8).equal(reference.view(torch.uint8))


def test_rotary_and_store_matches_separate_bf16_products():
    pytest.importorskip("triton")
    from drydistill.head_major_decode import rotate_and_store

    torch.manual_seed(18)
    opts = {"device": "cuda", "dtype": torch.bfloat16}
    q = torch.randn(2, 1, 4, 16, **opts)
    k = torch.randn(2, 1, 2, 16, **opts)
    v = torch.randn_like(k)
    keep = torch.tensor([0, 3, 8, 11, *range(16, 32)], device=q.device)
    capacity = 7
    keys = torch.full((2, keep.numel(), capacity), float("nan"), **opts)
    values = torch.full((2, 2, 16, capacity), float("nan"), **opts)
    positions = torch.tensor([1, 16], device=q.device, dtype=torch.int32)
    phase = torch.randn(1, 25, 16, device=q.device)
    cos, sin = [(fn(phase) * 1.208).to(q.dtype) for fn in (torch.cos, torch.sin)]
    expected_q, expected_k = apply_rotary_pos_emb(
        q, k, *(a[0, positions, None, :] for a in (cos, sin)), unsqueeze_dim=2,
    )
    result = rotate_and_store(q, k, v, keys, values, keep, positions, (cos, sin))
    torch.testing.assert_close(result, expected_q, atol=0, rtol=0)
    for row, slot in enumerate((positions % capacity).tolist()):
        torch.testing.assert_close(keys[row, :, slot], expected_k[row].flatten()[keep], atol=0, rtol=0)
        torch.testing.assert_close(values[row, :, :, slot], v[row, 0], atol=0, rtol=0)
        assert torch.isnan(keys[row]).sum().item() == keep.numel() * (capacity - 1)


@torch.inference_mode()
def test_head_major_graph_seeding_and_ragged_sliding_wrap():
    pytest.importorskip("triton")
    from drydistill.head_major_decode import HeadMajorDecoder
    from drydistill.static_packed_decode import StaticDecoder

    torch.manual_seed(37)
    config = Olmo3Config(
        vocab_size=64, hidden_size=128, intermediate_size=192, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, sliding_window=8,
        layer_types=["sliding_attention", "full_attention"], max_position_embeddings=64,
    )
    model = Olmo3ForCausalLM(config).to(device="cuda", dtype=torch.bfloat16).eval()
    for block in model.model.layers:
        # The first head has zero live key width, while the second has 30 live coordinates.
        block.self_attn.k_norm.weight[:32] = 0
        block.self_attn.k_norm.weight[[42, 58]] = 0
    ref = model(torch.randint(64, (2, 19), device="cuda"), use_cache=True).past_key_values
    original = StaticDecoder(model, batch=2, capacity=31, packed=True)
    optimized = HeadMajorDecoder(model, batch=2, capacity=31)
    for decoder in (original, optimized):
        decoder.seed(ref, length=19)
    assert original.cache_bytes() == optimized.cache_bytes()
    for _ in range(11):
        tokens = torch.randint(64, (2, 1), device="cuda")
        torch.testing.assert_close(optimized.step(tokens), original.step(tokens), atol=0.008, rtol=0.025)


@torch.inference_mode()
@pytest.mark.parametrize("chunk_size", [3, 13])
def test_direct_prefill_matches_native_sdpa_and_ring_contents(chunk_size):
    pytest.importorskip("triton")
    from drydistill.head_major_decode import HeadMajorDecoder
    from drydistill.olmo_rope import olmo_layer_rope

    torch.manual_seed(48)
    config = Olmo3Config(
        vocab_size=64, hidden_size=128, intermediate_size=192, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, sliding_window=8,
        layer_types=["sliding_attention", "full_attention"], max_position_embeddings=64,
    )
    model = Olmo3ForCausalLM(config).to(device="cuda", dtype=torch.bfloat16).eval()
    for block in model.model.layers:
        block.self_attn.k_norm.weight[:32] = 0
        block.self_attn.k_norm.weight[[42, 58]] = 0
    tokens = torch.randint(64, (2, 21), device="cuda")
    decoder = HeadMajorDecoder(model, batch=2, capacity=31)
    next_tokens = torch.randint(64, (2, 1), device="cuda")

    with olmo_layer_rope(model):
        past = None
        for part in tokens.split(chunk_size, dim=1):
            reference = model(part, past_key_values=past, use_cache=True, logits_to_keep=1)
            past = reference.past_key_values
    decoder.seed(past, length=21)
    saved = [(s.keys.clone(), s.values.clone()) for s in decoder.states]
    next_reference = decoder.step(next_tokens).clone()

    logits = decoder.prefill(tokens, chunk_size=chunk_size)
    assert decoder.length == 21
    torch.testing.assert_close(logits, reference.logits, atol=0.0, rtol=0.0)
    for state, layer, (keys, values) in zip(decoder.states, past.layers, saved, strict=True):
        tail = layer.keys.shape[-2]
        active = torch.arange(21-tail, 21, device=tokens.device) % state.capacity
        torch.testing.assert_close(state.keys[..., active], keys[..., active], atol=0.0, rtol=0.0)
        torch.testing.assert_close(state.values[..., active], values[..., active], atol=0.0, rtol=0.0)
    torch.testing.assert_close(decoder.step(next_tokens), next_reference, atol=0.0, rtol=0.0)
