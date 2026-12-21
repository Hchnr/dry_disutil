import runpy
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from transformers import Olmo3Config


@pytest.fixture
def runner(monkeypatch):
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    monkeypatch.syspath_prepend(str(scripts))
    return runpy.run_path(str(scripts / "query_layered_frontier.py"))


def test_layer_rope_policy_uses_plain_bounded_sliding_attention(runner):
    cfg = Olmo3Config(
        hidden_size=24, num_attention_heads=3, num_key_value_heads=3, num_hidden_layers=2,
        max_position_embeddings=4096, sliding_window=128,
        layer_types=["sliding_attention", "full_attention"],
        rope_parameters={"rope_type": "yarn", "rope_theta": 10000.0,
                         "factor": 4.0, "original_max_position_embeddings": 1024},
    )
    (local, scale), (full, full_scale) = runner["policy"](cfg, 2048, "cpu")
    assert scale == 1
    assert full_scale > 1
    assert local[0] == 128
    assert full[0] == 2048
    assert not torch.allclose(local / 128, full / 2048)


def test_covariance_rms_supplement_preserves_original_diagonal(runner):
    weight = torch.randn(8, 6, generator=torch.Generator().manual_seed(888))
    remove = torch.tensor([1, 0, 0, 1, 0, 1, 0, 1], dtype=torch.bool)
    gain = torch.ones(8)
    second = torch.eye(6) + torch.full((6, 6), 0.4)
    matrix, masked_gain, keep = runner["covariance_rms"](weight, gain, remove, 2, second, 17)
    assert matrix.shape == (6, 6)
    assert masked_gain[remove].count_nonzero() == 0
    torch.testing.assert_close(matrix[:len(keep)], weight[keep])
    torch.testing.assert_close(matrix[len(keep):].square().sum(0), weight[remove].square().sum(0))


def test_norm_tangent_matches_rms_jacobian_at_the_mean(runner):
    x = torch.tensor([0.3, 1.0, -0.4], dtype=torch.float64)
    norm = SimpleNamespace(weight=torch.tensor([2.0, 1.0, 1.5]), variance_epsilon=1e-6)
    exact = torch.autograd.functional.jacobian(lambda z: norm.weight * z / (z.square().mean() + 1e-6).sqrt(), x)
    tangent = runner["norm_map"](x, torch.zeros((3, 3), dtype=x.dtype), norm)
    torch.testing.assert_close(tangent, exact)
