"""Load separately factorized corrections for omitted OLMo Q and K outputs."""

from pathlib import Path

import torch
from safetensors.torch import load_file

from .olmo_shared_qk_residual import ResidualProjection, ResidualRMSNorm, SharedQKBasis
from .query_compact import CompactProjection
from .width_search import load_variable

FACTOR_FILE = "independent_qk_residual.safetensors"
SIDES = ("q", "k")
FIELDS = ("rows", "gains", "basis", "coefficients")


def install_independent_qk_layer(attn, tensors):
    prepared = {}
    for side in SIDES:
        proj, norm = getattr(attn, f"{side}_proj"), getattr(attn, f"{side}_norm")
        rows, gains, basis, coefficients = (tensors[f"{side}.{field}"] for field in FIELDS)
        if (
            not isinstance(proj, CompactProjection)
            or rows.ndim != 1
            or rows.dtype != torch.long
            or rows.numel() == 0
            or not rows.equal(rows.unique())
            or int(rows.min()) < 0
            or int(rows.max()) >= norm.weight.numel()
            or torch.isin(rows, proj.keep).any()
            or basis.ndim != 2
            or basis.shape[0] == 0
            or basis.shape[1] != proj.weight.shape[1]
            or coefficients.shape != (rows.numel(), basis.shape[0])
            or gains.shape != rows.shape
            or any(t.dtype != torch.bfloat16 for t in (basis, coefficients, gains))
            or not all(t.isfinite().all() for t in (basis, coefficients, gains))
        ):
            raise ValueError(f"Malformed independent residual factor for {side}")
        prepared[side] = (proj, norm, rows, gains, basis, coefficients)
    for side, (proj, norm, rows, gains, basis, coefficients) in prepared.items():
        input_basis = SharedQKBasis(basis)
        setattr(attn, f"{side}_residual_basis", input_basis)
        setattr(attn, f"{side}_proj", ResidualProjection(proj, input_basis, coefficients))
        setattr(attn, f"{side}_norm", ResidualRMSNorm(norm, rows, gains))


def load_independent_qk_residual(path, device):
    net = load_variable(path, device)
    tensors = load_file(Path(path) / FACTOR_FILE, device=str(device))
    keys = [f"{side}.{field}" for side in SIDES for field in FIELDS]
    if set(tensors) != {f"{i}.{key}" for i in range(len(net.model.layers)) for key in keys}:
        raise ValueError("Independent residual factors do not match the decoder layer inventory")
    for i, block in enumerate(net.model.layers):
        install_independent_qk_layer(block.self_attn, {key: tensors[f"{i}.{key}"] for key in keys})
    expected = getattr(net.config, "independent_qk_residual_parameters", None)
    if sum(p.numel() for p in net.parameters()) != expected:
        raise ValueError("The independent Q/K artifact loaded with an unexpected parameter count")
    return net.eval()
