import torch
from transformers import DynamicCache, Olmo3Config, Olmo3ForCausalLM

from drydistill.compact_cache import CompactDynamicCache, key_cache_indices, kv_bytes


def test_cache_requires_both_coordinates_of_a_rotary_plane():
    drop = torch.tensor([[True, False, True, True], [False, False, True, False]])
    assert key_cache_indices(drop).tolist() == [1, 3, 4, 5, 6, 7]


def test_pack_preserves_model_logits_through_full_and_sliding_cache():
    config = Olmo3Config(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        sliding_window=4,
        layer_types=["sliding_attention", "full_attention"],
    )
    model = Olmo3ForCausalLM(config).eval()
    with torch.no_grad():
        for layer in model.model.layers:
            layer.self_attn.k_norm.weight[[1, 5, 9, 13]] = 0
    regular = DynamicCache(config=config)
    compact = CompactDynamicCache(model)
    prompt = torch.tensor([[1, 12, 3, 7, 6, 8]])
    with torch.inference_mode():
        for inp in (prompt, torch.tensor([[14]]), torch.tensor([[2]])):
            a = model(inp, past_key_values=regular, use_cache=True).logits
            b = model(inp, past_key_values=compact, use_cache=True).logits
            torch.testing.assert_close(a, b)
    assert regular.get_seq_length() == compact.get_seq_length() == 8
    assert kv_bytes(compact)["storage"] < kv_bytes(regular)["storage"]
