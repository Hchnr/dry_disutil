import sys
from pathlib import Path
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from olmo2_ffn_diagonal_propagation import Marginals, attention_marginals, ffn_marginals, swiglu_marginals
from drydistill.weight_moments import Gaussian, add_attention, ff_metric_and_residual, quadrature, swiglu_moments


def test_coordinate_moments_match_dense_update_started_from_a_diagonal():
    gen = torch.Generator().manual_seed(7)
    mean = torch.randn(4, generator=gen)
    variances = torch.rand(4, generator=gen) + 0.3
    norm = SimpleNamespace(weight=torch.rand(4, generator=gen) + 0.2, variance_epsilon=1e-5)
    value, out = (torch.nn.Linear(4, 4, bias=False) for _ in range(2))
    layer = SimpleNamespace(self_attn=SimpleNamespace(v_proj=value, o_proj=out,
                           num_key_value_groups=1, head_dim=2), post_attention_layernorm=norm)
    vector = Marginals(mean, variances)
    dense = Gaussian(mean, torch.diag(variances))
    attention = attention_marginals(vector, layer, 0.25, 8)
    expected = add_attention(dense, layer, True, self_mass=0.25, other_tokens=8)
    torch.testing.assert_close(attention.mean, expected.mean)
    torch.testing.assert_close(attention.variance, expected.covariance.diagonal())

    gate, up, down = (torch.randn(shape, generator=gen) for shape in ((7, 4), (7, 4), (4, 7)))
    rules = quadrature("cpu")
    marginals = swiglu_marginals(gate, up, vector, *rules)
    full = swiglu_moments(gate, up, dense, *rules)
    torch.testing.assert_close(marginals.second, full.second)
    diagonal_metric, result = ffn_marginals(vector, gate, up, down, marginals, norm)
    metric, expected = ff_metric_and_residual(dense, dense, gate, up, down, full, None, norm)
    torch.testing.assert_close(diagonal_metric, metric)
    torch.testing.assert_close(result.mean, expected.mean)
    torch.testing.assert_close(result.variance, expected.covariance.diagonal())
