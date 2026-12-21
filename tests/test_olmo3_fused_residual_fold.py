import torch

from scripts.olmo3_fold_fused_compression_residual import residual_fit


def test_weighted_dual_reduced_rank_ridge_matches_primal_reference():
    generator = torch.Generator().manual_seed(1203)
    features = torch.randn(28, 13, generator=generator, dtype=torch.float64)
    discrepancy = torch.randn(28, 11, generator=generator, dtype=torch.float64)
    scales = torch.linspace(.15, 1.2, len(features), dtype=features.dtype)
    rank = 4

    update, penalty = residual_fit(features, discrepancy, scales, rank, .035)
    design = features * scales[:, None]
    target = discrepancy * scales[:, None]
    gram = design.T @ design + penalty * torch.eye(design.shape[1], dtype=features.dtype)
    triangular = torch.linalg.cholesky(gram)
    rhs = torch.linalg.solve_triangular(triangular, design.T @ target, upper=False)
    left, values, right = torch.linalg.svd(rhs, full_matrices=False)
    low_rank = (left[:, :rank] * values[:rank]) @ right[:rank]
    reference = torch.linalg.solve_triangular(triangular.T, low_rank, upper=True).T

    torch.testing.assert_close(update, reference, rtol=0, atol=1e-10)
    assert torch.linalg.matrix_rank(update) == rank
