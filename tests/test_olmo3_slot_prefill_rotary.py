import pytest
import torch
from transformers import Olmo3Config
from transformers.models.olmo3.modeling_olmo3 import Olmo3Attention, apply_rotary_pos_emb

from drydistill.compact_projection_prefill import _PrefillPair
from drydistill.olmo3_slot_prefill_rotary import _SlotPair
from drydistill.query_compact import CompactProjection


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires a CUDA Triton device")
@pytest.mark.parametrize("tokens", [3, 257])
@torch.inference_mode()
def test_compact_slot_epilogue_preserves_native_bf16_bits(tokens):
    torch.manual_seed(47)
    options = {"device": "cuda", "dtype": torch.bfloat16}
    config = Olmo3Config(hidden_size=4096, num_hidden_layers=1, num_attention_heads=32,
                        num_key_value_heads=32, layer_types=["full_attention"])
    attention = Olmo3Attention(config, 0).to(**options).eval()
    q_keep = list(range(20, 4096, 33))
    k_keep = list(range(11, 4096, 29))
    attention.q_proj = CompactProjection(4096, 4096, q_keep, 9, diagonal=True, **options)
    attention.k_proj = CompactProjection(4096, 4096, k_keep, 9, diagonal=True, **options)
    for projection, norm, keep in ((attention.q_proj, attention.q_norm, q_keep),
                                   (attention.k_proj, attention.k_norm, k_keep)):
        projection.weight.normal_(std=0.02)
        norm.weight.zero_()
        norm.weight[keep] = torch.randn(len(keep), **options)
    baseline = _PrefillPair(attention.q_proj, attention.k_proj)
    candidate = _SlotPair(attention)
    hidden = torch.randn((1, tokens, 4096), **options)
    phase = torch.randn((1, tokens, 64), device="cuda")
    phase = torch.cat((phase, phase), dim=-1)
    cos, sin = tuple((v * 1.2).to(hidden.dtype) for v in (phase.cos(), phase.sin()))
    q = attention.q_norm(baseline.project_q(hidden)).view(1, tokens, 32, 128).transpose(1, 2)
    k = attention.k_norm(baseline.project_k(hidden)).view(1, tokens, 32, 128).transpose(1, 2)
    reference = apply_rotary_pos_emb(q, k, cos, sin)
    candidate.position = cos, sin
    observed = [v.view(1, tokens, 32, 128).transpose(1, 2) for v in candidate.normalized(hidden)]
    for expected, value in zip(reference, observed, strict=True):
        assert expected.stride() == value.stride()
        assert expected.contiguous().view(torch.uint8).equal(value.contiguous().view(torch.uint8))
