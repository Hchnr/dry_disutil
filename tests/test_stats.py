import numpy as np
import torch
import torch.nn as nn
from drydistill.stats import (
    paired_interval,
    overlap,
    correlation,
    repeat_control,
    prediction,
    diagnostic,
    group_summary,
)


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate_proj = nn.Linear(12, 32, bias=False)
        self.up_proj = nn.Linear(12, 32, bias=False)
        self.down_proj = nn.Linear(32, 12, bias=False)

    def forward(self, x):
        return self.down_proj(torch.nn.functional.silu(self.gate_proj(x)) * self.up_proj(x))


@torch.no_grad()
def test_m0_control():
    torch.manual_seed(42)
    m = MLP()
    x = torch.randn(4, 32, 12)
    c = repeat_control(m, x, 1)
    assert c["auto_match_rate"] == 1
    assert (
        max(
            c[k]
            for k in (
                "matched_activation_relative",
                "permuted_relative",
                "expanded_relative",
                "restored_relative",
            )
        )
        < 1e-6
    )


def test_m0_corr_and_interval():
    x = torch.randn(4, 10, 16)
    assert overlap(torch.arange(120), torch.arange(120)) == 1
    assert float(correlation(x, x).min()) > 0.9999
    draws = np.random.default_rng(3).integers(0, 4, (100, 4))
    assert paired_interval([1] * 4, [2] * 4, draws) == [-1, -1, -1]
    result = group_summary(x, x, torch.randperm(16), draws)
    assert result["relative"] == 0 and result["rms_delta_b_a_ci"] == [0, 0, 0]


@torch.no_grad()
def test_m0_gaussian():
    torch.manual_seed(33)
    m = nn.Module()
    m.mlp = MLP()
    x = torch.randn(20, 1024, 12)
    p = prediction(m, False, "cpu", 1, 16)
    h = torch.nn.functional.silu(m.mlp.gate_proj(x)) * m.mlp.up_proj(x)
    ans = diagnostic(h, p)
    assert ans["energy_rho"] > 0.95
    assert ans["second_moment_rho"] > 0.95
