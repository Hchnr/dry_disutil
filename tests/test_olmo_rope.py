import torch
from transformers import Olmo3Config, Olmo3ForCausalLM

from drydistill.olmo_decode import rotary_tables
from drydistill.olmo_rope import olmo_layer_rope


def yarn_model():
    return Olmo3ForCausalLM(
        Olmo3Config(
            vocab_size=32,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=2,
            max_position_embeddings=64,
            layer_types=["sliding_attention", "full_attention"],
            rope_parameters={
                "rope_type": "yarn",
                "rope_theta": 10_000.0,
                "attention_factor": 1.2,
                "original_max_position_embeddings": 16,
                "factor": 4.0,
            },
        )
    ).eval()


def test_only_sliding_layers_use_plain_rotary_when_yarn_is_configured():
    model = yarn_model()
    seen = []

    def record(_layer, _args, kwargs):
        seen.append(float(kwargs["position_embeddings"][0][0, 0, 0]))

    tokens = torch.tensor([[1, 2, 3]])
    with torch.inference_mode(), olmo_layer_rope(model):
        handles = [
            layer.self_attn.register_forward_pre_hook(record, with_kwargs=True)
            for layer in model.model.layers
        ]
        model(tokens, use_cache=False)
    torch.testing.assert_close(torch.tensor(seen), torch.tensor([1.0, 1.2]))
    seen.clear()
    with torch.inference_mode():
        model(tokens, use_cache=False)
    for handle in handles:
        handle.remove()
    # Old Transformers used a common table. Builds with separate tables retain their native policy.
    expected = [1.0, 1.2] if "sliding_attention" in model.config.rope_parameters else [1.2, 1.2]
    torch.testing.assert_close(torch.tensor(seen), torch.tensor(expected))


def test_fast_decoder_tables_match_layer_specific_native_reference():
    model = yarn_model()
    tokens = torch.tensor([[1, 2, 3]])
    positions = torch.tensor([[0, 3, 11]])
    seen = []

    def record(_layer, _args, kwargs):
        seen.append(kwargs["position_embeddings"])

    with torch.inference_mode(), olmo_layer_rope(model):
        handles = [
            layer.self_attn.register_forward_pre_hook(record, with_kwargs=True)
            for layer in model.model.layers
        ]
        try:
            model(tokens, position_ids=positions, use_cache=False)
        finally:
            for handle in handles:
                handle.remove()
    emb = model.model.embed_tokens(tokens)
    legacy, previous_local = rotary_tables(model, emb, positions, layered=False)
    full, local = rotary_tables(model, emb, positions, layered=True)
    assert previous_local is None
    for actual, expected in ((local, seen[0]), (full, seen[1]), (legacy, full)):
        for x, y in zip(actual, expected, strict=True):
            torch.testing.assert_close(x, y, rtol=0, atol=0)
