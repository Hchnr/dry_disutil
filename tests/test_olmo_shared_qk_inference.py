from types import SimpleNamespace

import pytest
import torch
from transformers.models.olmo3.modeling_olmo3 import Olmo3RMSNorm

pytest.importorskip("triton")

from drydistill.olmo_independent_qk_residual import install_independent_qk_layer
from drydistill.olmo_layerwise_qk_inference import LayerwiseResidualPair
from drydistill.olmo_shared_qk_inference import SharedResidualPair
from drydistill.olmo_shared_qk_ordered_decode import QUALIFIED_TORCH, _inspect_means
from drydistill.olmo_shared_qk_residual import install_shared_qk_layer
from drydistill.query_compact import CompactProjection


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA BF16")
@pytest.mark.parametrize("independent", [False, True])
@torch.inference_mode()
def test_qk_pair_keeps_stock_rms_and_restored_slot_bits(independent):
    device = torch.device("cuda:0")
    dtype = torch.bfloat16
    generator = torch.Generator(device=device).manual_seed(2947)

    def draw(shape):
        return torch.randn(shape, device=device, dtype=dtype, generator=generator)

    attention = SimpleNamespace()
    factors = {} if independent else {"basis": draw((16, 128))}
    for side, shift in (("q", 0), ("k", 1)):
        hidden = CompactProjection(128, 128, list(range(shift, 95, 2)), 9, device, dtype, diagonal=True)
        hidden.weight.copy_(draw(hidden.weight.shape))
        norm = Olmo3RMSNorm(128).to(device, dtype=dtype)
        norm.weight.zero_()
        norm.weight[hidden.keep] = draw(hidden.keep.shape)
        setattr(attention, f"{side}_proj", hidden)
        setattr(attention, f"{side}_norm", norm)
        rows = torch.arange(96, 120 - shift, device=device)
        factors[f"{side}.rows"] = rows
        rank = 16 + shift * int(independent)
        if independent:
            factors[f"{side}.basis"] = draw((rank, 128))
        factors[f"{side}.coefficients"] = draw((len(rows), rank))
        factors[f"{side}.gains"] = draw(rows.shape)
    if independent:
        install_independent_qk_layer(attention, factors)
        pair = LayerwiseResidualPair(attention)
        assert not pair.shared
    else:
        install_shared_qk_layer(attention, factors)
        pair = SharedResidualPair(attention)
    for shape in ((1, 1, 128), (1, 256, 128), (8, 4, 128)):
        hidden = draw(shape).mul_(2 ** draw((*shape[:-1], 1)).float())
        target = tuple(n(p(hidden)) for p, n in zip(pair.proj, pair.norm, strict=True))
        actual = pair.norm_q(pair.q(hidden)), pair.norm_k(pair.k(hidden))
        assert all(torch.equal(a.view(torch.int16), b.view(torch.int16))
                   for a, b in zip(actual, target, strict=True))
        assert pair.pending is None
        direct_k = pair.norm_k(pair.k(hidden))
        assert torch.equal(direct_k.view(torch.int16), target[1].view(torch.int16))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA BF16")
@torch.inference_mode()
def test_ordered_inverse_rms_matches_native_single_row_fp32_bits():
    device = torch.device("cuda:0")
    if torch.__version__ != QUALIFIED_TORCH or torch.cuda.get_device_capability(device) != (9, 0):
        pytest.skip("requires the registered PyTorch and H100 CUDA reduction")
    generator = torch.Generator(device=device).manual_seed(6282)
    n = 257
    raw = torch.randn((n, 4096), device=device, generator=generator)
    raw.mul_(torch.exp2(torch.randint(-10, 11, raw.shape, device=device, generator=generator)))
    raw.masked_fill_(torch.rand(raw.shape, device=device, generator=generator) < .57, 0)
    raw = raw.bfloat16()
    inverse = torch.empty(n, device=device)
    with torch.cuda.device(device):
        _inspect_means[(n,)](raw, inverse, 1e-5, num_warps=16, enable_fp_fusion=False)
    expected = torch.stack([(x.float().square().mean(-1) + 1e-5).rsqrt() for x in raw])
    assert torch.equal(inverse.view(torch.int32), expected.view(torch.int32))
