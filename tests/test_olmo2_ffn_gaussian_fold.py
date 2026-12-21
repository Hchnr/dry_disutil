from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from olmo2_ffn_gaussian_fold import apply_layer, pair_second

from drydistill.weight_moments import Gaussian, quadrature


def test_joint_swiglu_moment_retains_cross_gate_up_dependence():
    dtype = torch.float64
    gaussian = Gaussian(torch.zeros(2, dtype=dtype), torch.eye(2, dtype=dtype))
    gate = torch.eye(2, dtype=dtype)
    up = gate.flip(0)
    moment = pair_second(gate, up, gaussian, torch.tensor([0]), torch.tensor([1]),
                         *quadrature("cpu", dtype, order=8))
    # h0 = SiLU(X)Y, h1 = SiLU(Y)X. E[X SiLU(X)] = 1/2 by normal symmetry.
    torch.testing.assert_close(moment, torch.tensor([0.25], dtype=dtype))


def test_ffn_fold_reproduces_the_linear_output_for_redundant_channels():
    prefix = "model.layers.0.mlp."
    gate = torch.ones(3, 2)
    up = torch.tensor([[2.0, 4.0], [1.0, 2.0], [0.0, 1.0]])
    down = torch.tensor([[1.0, 3.0, 2.0], [9.0, 8.0, 7.0]])
    state = {prefix + "gate_proj.weight": gate, prefix + "up_proj.weight": up,
             prefix + "down_proj.weight": down}
    apply_layer(state, 0, {"removed": [0], "folds": [[0, 1, 2.0]]})
    torch.testing.assert_close(state[prefix + "gate_proj.weight"], gate[1:])
    torch.testing.assert_close(state[prefix + "up_proj.weight"], up[1:])
    torch.testing.assert_close(state[prefix + "down_proj.weight"][:, 1], down[:, 2])
    x = torch.tensor([1.0, 0.5])
    expected = down @ (torch.nn.functional.silu(gate @ x) * (up @ x))
    actual = state[prefix + "down_proj.weight"] @ (
        torch.nn.functional.silu(state[prefix + "gate_proj.weight"] @ x) * (state[prefix + "up_proj.weight"] @ x)
    )
    torch.testing.assert_close(actual, expected)
