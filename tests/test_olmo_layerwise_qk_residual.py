from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file
from torch import nn
from transformers.models.olmo3.modeling_olmo3 import Olmo3RMSNorm

from drydistill import olmo_layerwise_qk_residual as mixed
from drydistill.query_compact import CompactProjection


class TinyFactors(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Module()
        self.model.layers = nn.ModuleList()
        for _ in range(2):
            block = nn.Module()
            block.self_attn = nn.Module()
            for side in ("q", "k"):
                setattr(block.self_attn, f"{side}_proj",
                        CompactProjection(4, 8, [0, 1, 3, 4], 1, "cpu", torch.bfloat16))
                setattr(block.self_attn, f"{side}_norm", Olmo3RMSNorm(8).bfloat16())
            self.model.layers.append(block)


def test_layerwise_checkpoint_keeps_one_shared_basis_and_two_separate_bases(tmp_path, monkeypatch):
    model = TinyFactors()
    generator = torch.Generator().manual_seed(27)

    def sample(*shape):
        return torch.randn(*shape, generator=generator, dtype=torch.bfloat16)

    weights = {"0.basis": sample(2, 4)}
    for layer in range(2):
        for side, rank in (("q", 2), ("k", 2 if layer == 0 else 3)):
            prefix = f"{layer}.{side}"
            weights[f"{prefix}.rows"] = torch.tensor([2, 5])
            weights[f"{prefix}.gains"] = sample(2)
            weights[f"{prefix}.coefficients"] = sample(2, rank)
            if layer == 1:
                weights[f"{prefix}.basis"] = sample(rank, 4)
    total = sum(p.numel() for p in model.parameters())
    total += sum(t.numel() for name, t in weights.items() if not name.endswith(".rows"))
    model.config = SimpleNamespace(
        layerwise_qk_factor_layout=["shared", "separate"],
        layerwise_qk_residual_parameters=total,
    )
    monkeypatch.setattr(mixed, "load_variable", lambda path, device: model)
    filename = tmp_path / mixed.FACTOR_FILE
    save_file(weights | {"1.basis": sample(2, 4)}, filename)
    with pytest.raises(ValueError, match="declared decoder layers"):
        mixed.load_layerwise_qk_residual(tmp_path, "cpu")
    save_file(weights, filename)
    loaded = mixed.load_layerwise_qk_residual(tmp_path, "cpu")
    a, b = (layer.self_attn for layer in loaded.model.layers)
    assert a.q_proj.basis_ref() is a.k_proj.basis_ref()
    assert b.q_proj.basis_ref() is not b.k_proj.basis_ref()
    assert b.q_proj.coefficients.shape[-1] == 2
    assert b.k_proj.coefficients.shape[-1] == 3
    assert not loaded.training
