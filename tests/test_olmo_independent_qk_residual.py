from types import SimpleNamespace

import torch
from torch.nn import functional as F
from transformers.models.olmo3.modeling_olmo3 import Olmo3RMSNorm

from drydistill.olmo_independent_qk_residual import install_independent_qk_layer
from drydistill.query_compact import CompactProjection


def test_unequal_qk_ranks_keep_original_rms_denominator():
    generator = torch.Generator().manual_seed(48)

    def sample(*shape):
        return torch.randn(*shape, dtype=torch.bfloat16, generator=generator)

    hidden = sample(2, 3, 7)
    tensors, expected = {}, {}
    attn = SimpleNamespace()
    for side, rank, rows in (("q", 2, [2, 5]), ("k", 3, [5, 6])):
        proj = CompactProjection(7, 8, [0, 1, 3, 4], 1, "cpu", torch.bfloat16)
        norm = Olmo3RMSNorm(8).bfloat16()
        with torch.no_grad():
            proj.weight.copy_(sample(*proj.weight.shape))
            norm.weight.copy_(sample(8))
            norm.weight[rows] = 0
        setattr(attn, f"{side}_proj", proj)
        setattr(attn, f"{side}_norm", norm)
        basis, coefficients, gains = sample(rank, 7), sample(len(rows), rank), sample(len(rows))
        indices = torch.tensor(rows)
        tensors.update({f"{side}.{key}": value for key, value in {
            "rows": indices, "gains": gains, "basis": basis, "coefficients": coefficients,
        }.items()})
        raw = proj(hidden)
        restoration = F.linear(F.linear(hidden, basis), coefficients)
        inverse = (raw.float().square().mean(-1, keepdim=True) + norm.variance_epsilon).rsqrt()
        extra = (restoration.float() * inverse * gains).bfloat16()
        expected[side] = norm(raw).index_copy(-1, indices, extra)

    install_independent_qk_layer(attn, tensors)
    assert attn.q_proj.basis_ref() is not attn.k_proj.basis_ref()
    for side in ("q", "k"):
        proj, norm = getattr(attn, f"{side}_proj"), getattr(attn, f"{side}_norm")
        torch.testing.assert_close(norm(proj(hidden)), expected[side], rtol=0, atol=0)
