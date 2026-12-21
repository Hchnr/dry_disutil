import torch

from drydistill.prefix_compress import energy_keep, fit_retained, strata


def test_dual_ridge_and_constrained_solution_match_primal():
    gen = torch.Generator().manual_seed(18)
    h = torch.randn(4, 7, 11, generator=gen, dtype=torch.float64)
    p, b = strata(h.flatten(0, 1), h.shape[1])
    assert torch.equal(p, h[:, 0])
    assert torch.equal(b, h[:, 1:].flatten(0, 1))
    down = torch.randn(3, h.shape[-1], generator=gen, dtype=torch.float64)
    keep = torch.tensor([0, 2, 3, 5, 8, 9])
    for rule in ("all", "body", "constrained"):
        fitted, meta = fit_retained(p, b, down, keep, rule, 0.01)
        x = torch.cat((p, b)) if rule == "all" else b
        design = x[:, keep]
        eye = torch.eye(len(keep), dtype=x.dtype)
        hess = design.T @ design + meta["ridge"] * eye
        rhs = design.T @ (x @ down.T) + meta["ridge"] * down[:, keep].T
        if rule == "constrained":
            constraints = p[:, keep]
            kkt = torch.cat(
                (
                    torch.cat((hess, constraints.T), dim=1),
                    torch.cat((constraints, p.new_zeros((len(p), len(p)))), dim=1),
                )
            )
            expected = torch.linalg.solve(kkt, torch.cat((rhs, p @ down.T)))[: len(keep)]
            assert meta["constraint_rank"] == len(p)
            torch.testing.assert_close(p[:, keep] @ fitted.T, p @ down.T)
        else:
            expected = torch.linalg.solve(hess, rhs)
        torch.testing.assert_close(fitted.T, expected)


def test_balanced_selection_independent_of_group_scale():
    prefix = torch.tensor([[100.0, 10.0, 20.0]], dtype=torch.float64)
    body = torch.tensor([[0.05, 0.4, 0.36]], dtype=torch.float64)
    down = torch.eye(3, dtype=torch.float64)
    assert energy_keep(prefix, body, down, 2, "all").tolist() == [0, 2]
    assert energy_keep(prefix, body, down, 2, "body").tolist() == [1, 2]
    assert energy_keep(prefix, body, down, 2, "balanced").tolist() == [0, 1]
    assert energy_keep(prefix * 1e-6, body, down, 2, "balanced").tolist() == [0, 1]


def test_duplicate_prefix_constraints_keep_a_finite_exact_solution():
    gen = torch.Generator().manual_seed(47)
    p = torch.randn(1, 8, generator=gen, dtype=torch.float64).repeat(3, 1)
    b = torch.randn(10, 8, generator=gen, dtype=torch.float64)
    down = torch.randn(3, 8, generator=gen, dtype=torch.float64)
    keep = torch.arange(6)
    fit, meta = fit_retained(p, b, down, keep, "constrained", 0.01)
    assert meta["constraint_rank"] == 1
    torch.testing.assert_close(p[:, keep] @ fit.T, p @ down.T)
