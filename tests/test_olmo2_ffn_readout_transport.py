import sys
from pathlib import Path
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from olmo2_ffn_diagonal_propagation import Marginals
from olmo2_ffn_readout_transport import normalized, pull_metric, readout_metric, rms_geometry


def test_readout_seed_matches_the_centered_native_rms_jacobian():
    generator = torch.Generator().manual_seed(8)
    mean = torch.randn(4, generator=generator)
    variance = torch.rand(4, generator=generator)
    head = torch.randn(9, 4, generator=generator)
    norm = SimpleNamespace(weight=torch.rand(4, generator=generator), variance_epsilon=1e-5)
    gain, radial = rms_geometry(mean, variance, norm)
    jacobian = gain[:, None] * (torch.eye(4) - radial[:, None] * mean)
    explicit = ((head - head.mean(0)) @ jacobian).square().sum(0)
    torch.testing.assert_close(readout_metric(head, Marginals(mean, variance), norm, 3), explicit)


def test_residual_metric_counts_self_cross_terms_and_neighbor_squares():
    tangent = torch.tensor([[-0.2, 0.9], [0.8, 0.3]])
    metric = torch.tensor([0.6, 1.7])
    mass, neighbors = 0.25, 8
    other = (1 - mass) / neighbors
    local = torch.eye(2) + mass * tangent
    remote = other * tangent
    form = torch.diag(metric)
    expected = (local.T @ form @ local + neighbors * remote.T @ form @ remote).diagonal()
    found = pull_metric(tangent, metric, mass, neighbors * other**2)
    torch.testing.assert_close(found, expected)
    torch.testing.assert_close(normalized(found, 0.5).mean(), torch.tensor(1.))
