import pytest
import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from drydistill.compact_cache import key_cache_indices, pack
from drydistill.packed_decode import inverse_projection, key_layout, normalized_projection


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires a CUDA Triton device")
@pytest.mark.parametrize("mask_type", ["none", "bool", "additive"])
def test_ragged_gqa_matches_dense_math_with_unequal_and_empty_heads(mask_type):
    pytest.importorskip("triton")
    from drydistill.packed_attention_kernels import packed_decode

    device = "cuda"
    generator = torch.Generator(device=device).manual_seed(514)
    shape = (2, 3, 257, 8)
    keys = torch.randn(shape, generator=generator, device=device)
    values = torch.randn(shape, generator=generator, device=device)
    query = torch.randn((2, 6, 1, 8), generator=generator, device=device)
    dropped = torch.tensor(
        [[0, 0, 1, 1, 0, 0, 1, 1], [1, 1, 1, 1, 1, 1, 1, 1], [0, 1, 0, 1, 0, 1, 0, 1]],
        device=device, dtype=torch.bool,
    )
    keys = keys.masked_fill(dropped[None, :, None, :], 0)
    keep = key_cache_indices(dropped)
    starts, indices = key_layout(keep, 3, 8)
    mask = None
    if mask_type != "none":
        keep_tokens = torch.ones((2, 1, 1, 257), dtype=torch.bool, device=device)
        keep_tokens[0, ..., :170] = False
        keep_tokens[1] = False
        mask = keep_tokens
        if mask_type == "additive":
            mask = torch.where(keep_tokens, 0.125, -torch.inf)

    scale = 8 ** -0.5
    with sdpa_kernel(SDPBackend.MATH):
        expected = F.scaled_dot_product_attention(query, keys, values, mask, enable_gqa=True, scale=scale)
    actual = packed_decode(query, pack(keys, keep), values, starts, indices, scale, mask)
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires a CUDA Triton device")
@pytest.mark.parametrize("rank,diagonal", [(0, False), (2, False), (2, True)])
def test_projection_normalization_includes_auxiliary_energy(rank, diagonal):
    pytest.importorskip("triton")
    from transformers.models.olmo3.modeling_olmo3 import Olmo3RMSNorm

    from drydistill.query_compact import CompactProjection

    device = "cuda"
    generator = torch.Generator(device=device).manual_seed(87)
    keep = [0, 1, 3, 6, 7]
    projection = CompactProjection(8, 8, keep, rank, device=device, dtype=torch.bfloat16, diagonal=diagonal)
    norm = Olmo3RMSNorm(8).to(device=device, dtype=torch.bfloat16)
    hidden = torch.randn((2, 3, 8), generator=generator, device=device, dtype=torch.bfloat16)
    with torch.no_grad():
        projection.weight.copy_(torch.randn(projection.weight.shape, generator=generator, device=device))
        norm.weight.copy_(torch.tensor([1., 0.5, 0., -0.4, 0., 0., 0.4, 1.2], device=device))
        ordinary = norm(projection(hidden))
        fused = normalized_projection(hidden, projection, norm, inverse_projection(projection))
    torch.testing.assert_close(fused, ordinary, atol=0.004, rtol=0.004)
