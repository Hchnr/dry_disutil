from types import SimpleNamespace

import pytest
import torch
from transformers.models.olmo3.modeling_olmo3 import Olmo3RMSNorm


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
@torch.inference_mode()
def test_prefill_epilogue_has_same_bf16_as_native_asymmetric_carriers():
    pytest.importorskip("triton")
    from drydistill.compact_gqa_prefill_epilogue import EpiloguePair
    from drydistill.compact_projection_prefill import _PrefillPair
    from drydistill.query_compact import CompactProjection

    torch.manual_seed(390813)
    modules, norms = [], []
    for width in (5120, 1024):
        keep = sorted(torch.randperm(width)[:width // 3 + 1].tolist())
        diagonal = width == 5120
        module = CompactProjection(5120, width, keep, 17 if diagonal else 16, "cuda", torch.bfloat16,
                                   diagonal=diagonal)
        module.weight.normal_(0., 0.02)
        module.weight[0].zero_()
        norm = Olmo3RMSNorm(width).to("cuda", dtype=torch.bfloat16)
        norm.weight.normal_(0., 0.8)
        norm.weight[[keep[0], module.energy_slot]] = -0.
        modules.append(module)
        norms.append(norm)
    pair = EpiloguePair(SimpleNamespace(q_norm=norms[0], k_norm=norms[1]), _PrefillPair(*modules))
    for batch, tokens in ((1, 197), (2, 101)):
        hidden = torch.randn(batch, tokens, 5120, dtype=torch.bfloat16, device="cuda")
        original = [norm(module(hidden)) for norm, module in zip(norms, modules, strict=True)]
        changed = pair.normalize(hidden)
        assert all(x.view(torch.uint8).equal(y.view(torch.uint8)) for x, y in zip(original, changed, strict=True))
