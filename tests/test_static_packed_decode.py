import pytest
import torch
from torch.nn.functional import scaled_dot_product_attention
from transformers import Olmo3Config, Olmo3ForCausalLM

from drydistill.compact_cache import pack
from drydistill.packed_decode import key_layout
from drydistill.static_packed_decode import StaticDecoder

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")


def test_variable_graph_lengths_ignore_preallocated_positions():
    pytest.importorskip("triton")
    from drydistill.packed_attention_kernels import packed_decode

    device = "cuda"
    torch.manual_seed(28)
    q = torch.randn(2, 4, 1, 8, device=device)
    k = torch.randn(2, 2, 260, 8, device=device)
    v = torch.randn_like(k)
    k[:, 0, :, 4:8] = 0
    keep = torch.tensor([0, 1, 2, 3, *range(8, 16)], device=device)
    lengths = torch.tensor([65, 129], dtype=torch.int32, device=device)
    expected = scaled_dot_product_attention(
        q, k, v, attn_mask=(torch.arange(260, device=device) < lengths[:, None])[:, None, None, :],
        enable_gqa=True,
    )
    output = packed_decode(q, pack(k, keep), v, *key_layout(keep, 2, 8), 8 ** -0.5, lengths=lengths)
    torch.testing.assert_close(output, expected, atol=2e-6, rtol=2e-6)


@torch.inference_mode()
def test_graph_seed_wraparound_matches_native_sliding_attention():
    pytest.importorskip("flash_attn")
    pytest.importorskip("triton")
    config = Olmo3Config(
        vocab_size=64, hidden_size=128, intermediate_size=192, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, sliding_window=8,
        layer_types=["sliding_attention", "full_attention"], max_position_embeddings=64,
    )
    torch.manual_seed(114)
    model = Olmo3ForCausalLM(config).to(device="cuda", dtype=torch.bfloat16).eval()
    for block in model.model.layers:
        block.self_attn.k_norm.weight[[2, 18, 42, 58]] = 0
    ref = model(torch.randint(64, (2, 19), device="cuda"), use_cache=True).past_key_values
    packed = StaticDecoder(model, batch=2, capacity=32, packed=True)
    dense = StaticDecoder(model, batch=2, capacity=32, packed=False)
    for decoder in (packed, dense):
        decoder.seed(ref, length=19)
    assert packed.cache_bytes() < dense.cache_bytes()
    for _ in range(11):
        tokens = torch.randint(64, (2, 1), device="cuda")
        teacher = model(tokens, past_key_values=ref, use_cache=True).logits
        torch.testing.assert_close(packed.step(tokens), teacher, atol=0.008, rtol=0.025)
        torch.testing.assert_close(dense.step(tokens), teacher, atol=0.008, rtol=0.025)
