"""Restore omitted OLMo Q/K outputs from a shared input factor after the original RMS."""

from pathlib import Path
from weakref import ref

import torch
from safetensors.torch import load_file
from torch import nn
from torch.nn import functional as F

from .query_compact import CompactProjection
from .width_search import load_variable

FACTOR_FILE = "shared_qk_residual.safetensors"


class SharedQKBasis(nn.Module):
    def __init__(self, weight):
        super().__init__()
        self.weight = nn.Parameter(weight)

    def forward(self, hidden):
        return F.linear(hidden, self.weight)


class ResidualProjection(nn.Module):
    def __init__(self, base, basis, coefficients):
        super().__init__()
        self.base = base
        self.basis_ref = ref(basis)
        self.coefficients = nn.Parameter(coefficients)

    def forward(self, hidden):
        base = self.base(hidden)
        extra = F.linear(self.basis_ref()(hidden), self.coefficients)
        return torch.cat((base, extra), dim=-1)


class ResidualRMSNorm(nn.Module):
    def __init__(self, base, rows, gains):
        super().__init__()
        self.base = base
        self.register_buffer("rows", rows, persistent=False)
        self.gains = nn.Parameter(gains)

    def forward(self, packed):
        raw, extra = packed.split((self.base.weight.numel(), self.gains.numel()), dim=-1)
        inverse_rms = (raw.float().square().mean(-1, keepdim=True) + self.base.variance_epsilon).rsqrt()
        restored = (extra.float() * inverse_rms * self.gains).to(raw.dtype)
        return self.base(raw).index_copy(-1, self.rows, restored)


def install_shared_qk_layer(attn, tensors):
    basis = tensors["basis"]
    if basis.ndim != 2 or basis.dtype != torch.bfloat16 or not basis.isfinite().all():
        raise ValueError("Expected a finite BF16 shared Q/K input basis")
    prepared = {}
    for side in ("q", "k"):
        proj, norm = getattr(attn, f"{side}_proj"), getattr(attn, f"{side}_norm")
        rows, coeff, gains = (tensors[f"{side}.{key}"] for key in ("rows", "coefficients", "gains"))
        if (
            not isinstance(proj, CompactProjection)
            or basis.shape[1] != proj.weight.shape[1]
            or rows.ndim != 1
            or rows.dtype != torch.long
            or not len(rows)
            or not rows.equal(rows.unique())
            or int(rows.min()) < 0
            or int(rows.max()) >= norm.weight.numel()
            or torch.isin(rows, proj.keep).any()
            or coeff.shape != (len(rows), len(basis))
            or gains.shape != rows.shape
            or coeff.dtype != basis.dtype
            or gains.dtype != basis.dtype
            or not coeff.isfinite().all()
            or not gains.isfinite().all()
        ):
            raise ValueError(f"Invalid omitted high-band Q/K factor rows for {side}")
        prepared[side] = (proj, norm, rows, coeff, gains)
    attn.shared_qk_basis = SharedQKBasis(basis)
    for side, (proj, norm, rows, coeff, gains) in prepared.items():
        setattr(attn, f"{side}_proj", ResidualProjection(proj, attn.shared_qk_basis, coeff))
        setattr(attn, f"{side}_norm", ResidualRMSNorm(norm, rows, gains))


def load_shared_qk_residual(path, device):
    net = load_variable(path, device)
    tensors = load_file(Path(path) / FACTOR_FILE, device=str(device))
    keys = ("basis", *(f"{s}.{k}" for s in ("q", "k") for k in ("rows", "coefficients", "gains")))
    if len(tensors) != len(keys) * len(net.model.layers):
        raise ValueError("Shared residual tensor inventory does not match the full model depth")
    for i, block in enumerate(net.model.layers):
        install_shared_qk_layer(block.self_attn, {k: tensors[f"{i}.{k}"] for k in keys})
    expected = getattr(net.config, "shared_qk_residual_parameters", None)
    if sum(p.numel() for p in net.parameters()) != expected:
        raise ValueError("Shared Q/K checkpoint parameter count differs on standard load")
    return net.eval()
