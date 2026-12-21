"""Measure column-energy similarity and update alignment across three OLMo teachers."""

import argparse
from itertools import combinations
from pathlib import Path

import torch

from drydistill.fusion_export import Weights, check_sources, groups
from scripts.ifeval_run import REPORTS, write_table
from scripts.selective_column_merge import PROJECTION, energy_coefficients, normalized_energy

TEACHERS = ("code", "math", "if")


def cosine(a, b):
    return float((a * b).sum() / (a.norm() * b.norm()).clamp_min(1e-30))


def energy_statistics(delta, log_base):
    energy = delta.square().sum(dim=0)
    active = energy >= energy.quantile(0.75)
    log_energy = energy.clamp_min(1e-30).log()
    centered = log_energy - log_energy.mean()
    return energy, active, centered, cosine(centered, log_base)


def compare(a, b, stats_a, stats_b):
    energy_a, active_a, centered_a, base_corr_a = stats_a
    energy_b, active_b, centered_b, base_corr_b = stats_b
    weights = energy_coefficients(energy_a, energy_b)
    num_active_a, num_active_b = int(active_a.sum()), int(active_b.sum())
    scores = torch.stack([normalized_energy(energy_a), normalized_energy(energy_b)])
    total = scores.sum(dim=0)
    dominance = scores.max(dim=0).values / total.clamp_min(1e-30)
    return {
        "columns": len(active_a),
        "top_quartile_a": num_active_a,
        "top_quartile_b": num_active_b,
        "intersection": int((active_a & active_b).sum()),
        "independent_intersection": num_active_a * num_active_b / len(active_a),
        "selected_a": int((weights > 0.5).sum()),
        "selected_b": int((weights < 0.5).sum()),
        "nonzero_columns": int((total > 0).sum()),
        "dominant_share_at_least_060": int((dominance >= 0.60).sum()),
        "dominant_share_at_least_070": int((dominance >= 0.70).sum()),
        "dominant_share_at_least_080": int((dominance >= 0.80).sum()),
        "dominant_share_p99": float(dominance.quantile(0.99)),
        "log_column_energy_correlation": cosine(centered_a, centered_b),
        "a_log_energy_base_correlation": base_corr_a,
        "b_log_energy_base_correlation": base_corr_b,
        "update_cosine": cosine(a, b),
    }


@torch.inference_mode()
def scan(root, device):
    teachers = {name: Weights(root / f"olmo-{name}") for name in TEACHERS}
    base = Weights(root / "olmo-base")
    for a, b in combinations(teachers.values(), 2):
        check_sources(a, b, base)
    rows = []
    for layer, _, keys in groups(teachers["code"]):
        for key in keys:
            match = PROJECTION.match(key)
            if match is None:
                continue
            w0 = base.tensor(key, device).float()
            updates = {name: ckpt.tensor(key, device).float() - w0 for name, ckpt in teachers.items()}
            log_base = w0.square().sum(dim=0).clamp_min(1e-30).log()
            stats = {
                name: energy_statistics(update, log_base - log_base.mean())
                for name, update in updates.items()
            }
            for a, b in combinations(TEACHERS, 2):
                rows.append(
                    {
                        "layer": layer + 1,
                        "projection": match[2],
                        "teacher_a": a,
                        "teacher_b": b,
                        **compare(updates[a], updates[b], stats[a], stats[b]),
                    }
                )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, default=Path("data/models"))
    parser.add_argument("--device", type=torch.device, default=torch.device("cpu"))
    parser.add_argument("--output", type=Path, default=REPORTS / "ifeval_column_geometry.csv")
    args = parser.parse_args()
    torch.set_num_threads(4)
    rows = scan(args.models, args.device)
    write_table(args.output, rows)
    print(len(rows), "paired projection statistics", flush=True)


if __name__ == "__main__":
    main()
