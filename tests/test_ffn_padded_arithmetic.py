import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from scripts.bench_qwen15b_ffn_padded_backing import PaddedFFNViews
from scripts.olmo32b_ffn_input_balanced import third_blocks
from scripts.olmo32b_ffn_input_transport import compact_mlp, folded_weight
from scripts.olmo32b_ffn_restored_arithmetic import RestoredFFNArithmetic


def small_mlp():
    mlp = nn.Module()
    mlp.gate_proj = nn.Linear(4, 3, bias=False, dtype=torch.bfloat16)
    mlp.up_proj = nn.Linear(4, 3, bias=False, dtype=torch.bfloat16)
    mlp.down_proj = nn.Linear(3, 4, bias=False, dtype=torch.bfloat16)
    for module in mlp.children():
        torch.nn.init.constant_(module.weight, 0.5)
    return mlp


def test_padding_views_keep_original_logical_weights_and_outputs():
    mlp = small_mlp()
    model = SimpleNamespace(model=SimpleNamespace(layers=[SimpleNamespace(mlp=mlp)]))
    matrices = [m.weight.detach().clone() for m in mlp.children()]
    x, hidden = torch.ones((2, 4, 4), dtype=torch.bfloat16), torch.ones((2, 4, 3), dtype=torch.bfloat16)
    expected = (mlp.gate_proj(x), mlp.up_proj(x), mlp.down_proj(hidden))
    backing = PaddedFFNViews(model)

    assert backing.padding_bytes > 0
    for old, module in zip(matrices, mlp.children(), strict=True):
        assert old.equal(module.weight)
    with backing.active():
        for src, out, module in zip((x, x, hidden), expected, mlp.children(), strict=True):
            assert out.equal(module(src))
            assert out[:, :1].equal(module(src[:, :1].contiguous()))


def test_restored_parent_shape_preserves_retained_channel_order_and_arithmetic():
    mlp = small_mlp()
    model = SimpleNamespace(model=SimpleNamespace(layers=[SimpleNamespace(mlp=mlp)]))
    x = torch.arange(16, dtype=torch.bfloat16).view(1, 4, 4)
    gate, up = mlp.gate_proj(x), mlp.up_proj(x)
    original = mlp.down_proj(gate * up)
    shape = RestoredFFNArithmetic(model, [5], {0: {"removed": [1, 3], "width": 3}})

    with shape.active():
        assert gate.equal(mlp.gate_proj(x))
        assert up.equal(mlp.up_proj(x))
        assert original.equal(mlp.down_proj(mlp.gate_proj(x) * mlp.up_proj(x)))

    assert original.equal(mlp.down_proj(gate * up))


def test_compact_ffn_folds_shared_input_donors_into_both_projections():
    mlp = small_mlp()
    mlp.act_fn = nn.SiLU()
    a, b = torch.tensor([[1, 2], [2, 1]], dtype=torch.bfloat16)
    x = torch.stack((a, a, b, a - b), dim=-1)
    retained, omitted = torch.tensor([0, 2]), torch.tensor([1, 3])
    donors = torch.tensor([[0, 2], [0, 2]])
    coefficients = torch.tensor([[1., 0.], [1., -1.]])
    expected = mlp.down_proj(mlp.act_fn(mlp.gate_proj(x)) * mlp.up_proj(x))

    for projection in (mlp.gate_proj, mlp.up_proj):
        direct, folded = folded_weight(projection.weight, retained, omitted, donors, coefficients)
        assert not F.linear(x[:, retained], direct).equal(projection(x))
        projection.weight = nn.Parameter(folded)

    assert compact_mlp(mlp, retained, x).equal(expected)


def test_balanced_allocator_pays_the_exact_weight_budget_at_lowest_risk():
    assert third_blocks({0: 3, 1: 5, 2: 2, 3: 3}, {0: 1., 1: 0.8, 2: 0.2, 3: 0.1}, 5) == (2, 3)
