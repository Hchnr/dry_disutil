import torch

from drydistill.weight_moments import quadrature
from scripts.export_olmo31_independent_ffn_frontier import FOLD, SLICE, narrow, select_donors
from scripts.olmo2_ffn_diagonal_propagation import Marginals, swiglu_marginals


def test_ffn_fold_is_invariant_to_up_down_coordinate_scaling():
    gen = torch.Generator().manual_seed(781)
    dims, wide = 9, 12
    gate, up = [torch.randn(wide, dims, dtype=torch.float64, generator=gen) for _ in range(2)]
    gate[4:8], up[4:8] = gate[:4], up[:4]
    down = torch.randn(8, wide, dtype=torch.float64, generator=gen)
    removed = torch.tensor([0, 1, 2, 3])
    nodes = quadrature("cpu", dtype=torch.float64, order=16)
    distributions = (
        Marginals(torch.zeros(dims, dtype=torch.float64), torch.ones(dims, dtype=torch.float64)),
        Marginals(torch.linspace(-.2, .2, dims, dtype=torch.float64),
                  torch.linspace(.8, 1.2, dims, dtype=torch.float64)),
    )
    plan = {"fold_candidates": 8, "pair_batch": 32, "relative_ridge": .1,
            "physical_donor_step_cap": .15, "fold_both_regimes_recovery_floor": .05}

    def folds(u, d):
        regimes = [(inputs, swiglu_marginals(gate, u, inputs, *nodes), None) for inputs in distributions]
        return select_donors(gate, u, d, regimes, removed, plan, nodes)

    before = folds(up, down)
    scale = torch.linspace(.6, 1.8, wide, dtype=torch.float64)
    after = folds(up * scale[:, None], down / scale)
    assert len(before) == len(after) == len(removed)
    for (cut, donor, coefficient, risk), (a_cut, a_donor, a_coefficient, a_risk) in zip(before, after, strict=True):
        assert (cut, donor) == (a_cut, a_donor)
        expected = (coefficient * scale[cut] / scale[donor]).float()
        torch.testing.assert_close(torch.tensor(a_coefficient), expected)
        torch.testing.assert_close(torch.tensor(a_risk), torch.tensor(risk))


def test_fold_changes_only_registered_retained_down_column_and_respects_bf16_step_cap():
    prefix = "model.layers.0.mlp."
    source = {
        prefix + "gate_proj.weight": torch.arange(12, dtype=torch.bfloat16).view(3, 4),
        prefix + "up_proj.weight": torch.arange(12, 24, dtype=torch.bfloat16).view(3, 4),
        prefix + "down_proj.weight": torch.tensor([[.81, 1., .3], [.23, .9, .8]], dtype=torch.bfloat16),
    }
    rows = {"layer": 0, "removed": [0], "folds": [[0, 1, 1.0, [.5, .5]]]}
    sliced, folded = source.copy(), source.copy()
    _, _ = narrow(source, sliced, rows, SLICE, .15)
    _, steps = narrow(source, folded, rows, FOLD, .15)
    assert .12 < steps[0] <= .15
    for part in ("gate", "up"):
        assert torch.equal(folded[prefix + part + "_proj.weight"], sliced[prefix + part + "_proj.weight"])
    assert torch.equal(folded[prefix + "down_proj.weight"][:, 1], sliced[prefix + "down_proj.weight"][:, 1])
    assert not torch.equal(folded[prefix + "down_proj.weight"][:, 0], sliced[prefix + "down_proj.weight"][:, 0])
