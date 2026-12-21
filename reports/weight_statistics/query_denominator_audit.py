"""CPU Gram and adversarial-direction audit for removed OLMo query rows."""

import csv
import json
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from scipy.linalg import eigh

ROOT = Path("data/models/olmo-base")
OUT = Path("reports/weight_statistics/query_denominator_audit.csv")
RADII = (4, 16, 64)
RANKS = (0, 4, 16, 64)


def read(root, mapping, key):
    with safe_open(root / mapping[key], framework="pt", device="cpu") as source:
        return source.get_tensor(key).double()


def top_symmetric(matrix, count):
    x = np.asarray((matrix + matrix.T) * 0.5)
    values, vectors = eigh(x, subset_by_index=(len(x) - count, len(x) - 1))
    return torch.tensor(values[::-1].copy()), torch.tensor(vectors[:, ::-1].copy())


def difference(original, reconstructed):
    return (reconstructed / original - 1).abs()


def audit_layer(weights, gain, layer, eps):
    mask = (weights.norm(dim=1) < 0.01) & (gain.abs() < 1e-6)
    kept, removed = weights[~mask], weights[mask]
    dim = len(weights)
    current_squared_eps = dim * eps
    k_energy, k_vectors = torch.linalg.eigh(kept @ kept.T)
    kv = k_vectors.T @ kept
    rv = removed @ kv.T
    rr = removed @ removed.T
    plain_values, plain_vectors = top_symmetric(rr, max(RANKS) + 1)
    plain_rows = plain_vectors.T @ removed
    removed_energy_by_coordinate = removed.square().sum(dim=0)
    rng = torch.Generator().manual_seed(20261218 + layer)
    random_input = torch.randn((weights.shape[1], 64), generator=rng, dtype=torch.float64)
    random_input /= random_input.norm(dim=0)

    for radius in RADII:
        shift = current_squared_eps / radius**2
        inverse = 1 / (k_energy.clamp_min(0) + shift)
        kernel = (rr - (rv * inverse) @ rv.T) / shift
        values, vectors = top_symmetric(kernel, max(RANKS) + 1)
        rows = vectors.T @ removed
        random_x = radius * random_input
        random_keep = (kept @ random_x).square().sum(dim=0)
        random_exact = current_squared_eps + random_keep + (removed @ random_x).square().sum(dim=0)
        for rank in RANKS:
            lam = float(values[rank])
            alpha = lam / (2 + lam)
            alpha_rows = rows[:rank] * (1 - alpha / values[:rank]).sqrt()[:, None]

            w = rows[rank]
            direction = (w - ((kv @ w) * inverse) @ kv) / shift
            x = radius * direction / direction.norm()
            keep = (kept @ x).square().sum()
            known = keep + current_squared_eps
            dropped = (removed @ x).square().sum()
            exact = known + dropped
            assert abs(float(dropped / known) - lam) < 5e-7 * max(1, lam)
            generalized = (rows[:rank] @ x).square().sum() + known
            centered = (alpha_rows @ x).square().sum() + (1 + alpha) * known
            plain = (plain_rows[:rank] @ x).square().sum() + known
            diagonal_tail = removed_energy_by_coordinate - plain_rows[:rank].square().sum(dim=0)
            assert float(diagonal_tail.min()) >= -1e-12
            plain_with_diagonal_tail = plain + diagonal_tail @ x.square()
            expected_generalized_bound = lam / (1 + lam)
            assert abs(float(difference(exact, generalized)) - expected_generalized_bound) < 1e-7
            assert abs(float(difference(exact, centered)) - alpha) < 1e-7

            plain_random = (
                current_squared_eps + random_keep + (plain_rows[:rank] @ random_x).square().sum(dim=0)
            )
            plain_diag_random = plain_random + diagonal_tail @ random_x.square()
            centered_random = (1 + alpha) * (current_squared_eps + random_keep) + (
                alpha_rows @ random_x
            ).square().sum(dim=0)
            yield {
                "layer": layer,
                "removed_rows": int(mask.sum()),
                "radius": radius,
                "rank": rank,
                "ordinary_eigenvalue_r_plus_1": float(plain_values[rank]),
                "generalized_eigenvalue_r_plus_1": lam,
                "truncated_relative_squared_denominator_bound": expected_generalized_bound,
                "centered_relative_squared_denominator_bound": alpha,
                "truncated_adversarial_relative_error": float(difference(exact, generalized)),
                "centered_adversarial_relative_error": float(difference(exact, centered)),
                "ordinary_pca_relative_error_on_generalized_adversary": float(difference(exact, plain)),
                "pca_and_diagonal_tail_relative_error_on_generalized_adversary": float(
                    difference(exact, plain_with_diagonal_tail)
                ),
                "ordinary_pca_relative_error_max_64_isotropic": float(
                    difference(random_exact, plain_random).max()
                ),
                "pca_and_diagonal_tail_relative_error_max_64_isotropic": float(
                    difference(random_exact, plain_diag_random).max()
                ),
                "centered_relative_error_max_64_isotropic": float(
                    difference(random_exact, centered_random).max()
                ),
            }


def main():
    index = json.loads((ROOT / "model.safetensors.index.json").read_text())["weight_map"]
    eps = json.loads((ROOT / "config.json").read_text())["rms_norm_eps"]
    rows = []
    for layer in (1, 2):
        initial = f"model.layers.{layer - 1}.self_attn."
        weights = read(ROOT, index, initial + "q_proj.weight")
        gain = read(ROOT, index, initial + "q_norm.weight")
        rows.extend(audit_layer(weights, gain, layer, eps))
        print(f"Audited layer {layer}, dropped rows {rows[-1]['removed_rows']}", flush=True)
    with OUT.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
