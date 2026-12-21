from types import SimpleNamespace

import torch
from torch.nn import functional as F
from transformers.models.olmo3.modeling_olmo3 import Olmo3RMSNorm

from drydistill.olmo_shared_qk_residual import install_shared_qk_layer
from drydistill.query_compact import CompactProjection


def test_shared_basis_uses_original_rms_and_preserves_other_coordinates():
    torch.manual_seed(104)
    attn = SimpleNamespace()
    hidden = torch.randn(2, 3, 7, dtype=torch.bfloat16)
    record = {"basis": torch.randn(2, 7, dtype=torch.bfloat16)}
    baseline = {}
    for side in ("q", "k"):
        proj = CompactProjection(7, 8, [0, 1, 3, 4], 1, "cpu", torch.bfloat16)
        norm = Olmo3RMSNorm(8).bfloat16()
        with torch.no_grad():
            proj.weight.copy_(torch.randn_like(proj.weight))
            norm.weight[2] = 0
            norm.weight[5] = 0
        setattr(attn, f"{side}_proj", proj)
        setattr(attn, f"{side}_norm", norm)
        record[f"{side}.rows"] = torch.tensor([2, 5])
        record[f"{side}.coefficients"] = torch.randn(2, 2, dtype=torch.bfloat16)
        record[f"{side}.gains"] = torch.tensor([.35, 1.5], dtype=torch.bfloat16)
        raw = proj(hidden)
        baseline[side] = (raw, norm(raw))
    install_shared_qk_layer(attn, record)
    assert attn.q_proj.basis_ref() is attn.k_proj.basis_ref()
    assert len(list(attn.shared_qk_basis.parameters())) == 1
    for side in ("q", "k"):
        out = getattr(attn, f"{side}_norm")(getattr(attn, f"{side}_proj")(hidden))
        raw, expected = baseline[side]
        factor = F.linear(F.linear(hidden, record["basis"]), record[f"{side}.coefficients"])
        scaled = factor.float() * (raw.float().pow(2).mean(-1, keepdims=True) + 1e-6).rsqrt()
        expected = expected.index_copy(
            -1, record[f"{side}.rows"], (scaled * record[f"{side}.gains"]).bfloat16(),
        )
        torch.testing.assert_close(out, expected, rtol=0, atol=0)
