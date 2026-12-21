"""Exact dual form of diagonally shrunk two-teacher RegMean."""

import math

import torch


class DualRegMean:
    """Factor one common two-teacher system and solve rows against either teacher."""

    def __init__(self, target_inputs, anchor_inputs, alpha=0.9):
        if (target_inputs.ndim != 2 or anchor_inputs.ndim != 2 or target_inputs.shape[1] != anchor_inputs.shape[1]
                or not target_inputs.numel() or not anchor_inputs.numel() or not 0 < alpha < 1):
            raise ValueError("Expected two nonempty input matrices with a common coordinate system")
        self.target_rows = target_inputs.shape[0]
        inputs = (target_inputs.double(), anchor_inputs.double())
        self.u = torch.cat([x * math.sqrt(alpha / len(x)) for x in inputs])
        diagonal = [(1 - alpha) * x.square().mean(0) for x in inputs]
        self.target_diagonal = diagonal[0]
        self.total_diagonal = diagonal[0] + diagonal[1]
        self.inv_root = self.total_diagonal.rsqrt().masked_fill(self.total_diagonal == 0, 0)
        self.scaled = self.u * self.inv_root
        gram = self.scaled @ self.scaled.T
        gram.diagonal().add_(1)
        self.factor = torch.linalg.cholesky(gram)

    def solve(self, target, anchor, check=False):
        delta = target.double() - anchor.double()
        target_rows = self.u[:self.target_rows]
        rhs = delta * self.target_diagonal + ((delta @ target_rows.T) @ target_rows)
        z = rhs * self.inv_root
        correction = torch.cholesky_solve((z @ self.scaled.T).T.contiguous(), self.factor).T
        update = (z - correction @ self.scaled) * self.inv_root
        relative = None
        if check:
            recon = update * self.total_diagonal + ((update @ self.u.T) @ self.u)
            relative = float((recon - rhs).norm() / rhs.norm().clamp_min(1e-30))
        return anchor.double() + update, relative
