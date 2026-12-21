import pytest
import torch


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@torch.inference_mode()
def test_fixed_shape_keeps_logits_and_valid_cache_when_a_request_moves_lanes():
    pytest.importorskip("flash_attn")
    from transformers import Olmo3Config, Olmo3ForCausalLM

    from drydistill.olmo_fixed_shape_decode import FixedShapeDecoder

    torch.manual_seed(36270)
    cfg = Olmo3Config(
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        hidden_size=256,
        vocab_size=384,
        intermediate_size=320,
        max_position_embeddings=256,
        layer_types=["sliding_attention", "full_attention"],
        sliding_window=128,
        pad_token_id=0,
    )
    model = Olmo3ForCausalLM(cfg).eval().to("cuda", dtype=torch.bfloat16)
    kwargs = {"context": 128, "physical_batch": 4, "prompt_bucket": 16, "max_prompt": 64}
    one, many = (FixedShapeDecoder(model, batch=batch, **kwargs) for batch in (1, 4))
    prompt = list(range(1, 18))
    siblings = [list(range(20, 32)), list(range(40, 65))]
    single = one.prefill([prompt], [0])
    grouped = many.prefill([*siblings, prompt], [0, 1, 3])
    assert torch.equal(single[0].view(torch.int16), grouped[2].view(torch.int16))
    length = len(prompt)
    first = one.step([4], [length])[0]
    second = many.step([2, 3, 0, 4], [len(siblings[0]), len(siblings[1]), 0, length])[3]
    assert first == second
    assert torch.equal(one.decode_logits[0].view(torch.int16), many.decode_logits[3].view(torch.int16))

    # Prefilling a sibling while the request is live cannot overwrite its cache.
    many.prefill([[2, 9]], [0])
    for reference, actual in zip(one.cache, many.cache, strict=True):
        assert torch.equal(reference[:, 0, :length + 1].view(torch.int16),
                           actual[:, 3, :length + 1].view(torch.int16))
